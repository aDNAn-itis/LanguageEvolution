#!/usr/bin/env python3
"""Build default example datasets for signature and segmentation review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from analysis import (
    compare_segmented_form_tables,
    sample_segmentation_differences_by_signature,
    signature_distribution,
)
from commands.signature_examples import _examples_for_signatures, _load_segmented_forms
from dataset_io.output import SEGMENTED_FORMS_FILENAME
from paradigms import default_profile_for_language, resolve_cells
from paths import DATA_ROOT, PROJECT_ROOT, SEGMENTED_ROOT
from signatures import build_signature_tables
from utils import ensure_directory, parse_signature, positive_int


DEFAULT_OUTPUT_DIR = DATA_ROOT / "analysis" / "segmentation_examples"
DEFAULT_LANGUAGES = ("estonian", "finnish", "french", "hungarian", "italian", "latin")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write default signature and segmentation-difference example datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated example CSVs",
    )
    parser.add_argument(
        "--language",
        action="append",
        default=None,
        help="Language to include; repeatable. Defaults to supported review languages.",
    )
    parser.add_argument(
        "--examples-per-signature",
        type=positive_int,
        default=2,
        help="Maximum lexeme examples per signature",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for reproducible example selection",
    )
    parser.add_argument(
        "--segmented-root",
        type=Path,
        default=SEGMENTED_ROOT,
        help="Root containing data/segmented-style run directories",
    )
    parser.add_argument(
        "--rule-method",
        default="rule_based",
        help="Method token for rule-based segmented runs",
    )
    parser.add_argument(
        "--llm-method",
        default="llm",
        help="Method token for LLM segmented runs",
    )
    return parser


def _latest_run_dir(root: Path, language: str, method: str) -> Optional[Path]:
    method_dir = root.expanduser().resolve() / language / method
    if not method_dir.exists():
        return None
    if (method_dir / SEGMENTED_FORMS_FILENAME).exists():
        return method_dir
    candidates = [
        path
        for path in method_dir.iterdir()
        if path.is_dir() and (path / SEGMENTED_FORMS_FILENAME).exists()
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.name, reverse=True)[0]


def _cell_order(language: str) -> tuple[str, Optional[list[str]]]:
    try:
        profile_id = default_profile_for_language(language)
    except (KeyError, ValueError):
        return "", None
    return profile_id, resolve_cells(profile_id)


def _signature_values(table: pd.DataFrame) -> list[str]:
    dist = signature_distribution(parse_signature(value) for value in table["signature"])
    return [str(value) for value in dist["signature"].tolist()]


def _build_signature_examples(
    forms_path: Path,
    *,
    cell_order: Optional[Sequence[str]],
    examples_per_signature: int,
    seed: int,
) -> pd.DataFrame:
    table, _ = _load_segmented_forms(
        forms_path,
        cell_order=cell_order,
        require_complete_paradigm=cell_order is not None,
    )
    return _examples_for_signatures(
        table,
        signatures=_signature_values(table),
        n=examples_per_signature,
        seed=seed,
    )


def _build_signature_table(
    forms: pd.DataFrame,
    *,
    cell_order: Optional[Sequence[str]],
) -> pd.DataFrame:
    rows = forms.fillna("").to_dict(orient="records")
    lexeme_rows, _ = build_signature_tables(
        rows,
        cell_order=cell_order,
        require_complete_paradigm=cell_order is not None,
    )
    return pd.DataFrame(lexeme_rows)


def _write_csv(path: Path, table: pd.DataFrame) -> Path:
    output = path.expanduser().resolve()
    ensure_directory(output.parent)
    table.to_csv(output, index=False)
    return output


def _display_path(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = ensure_directory(args.output_dir)
    segmented_root = args.segmented_root.expanduser().resolve()
    languages = tuple(args.language or DEFAULT_LANGUAGES)
    summary: list[dict[str, object]] = []

    for language in languages:
        language_token = language.strip().lower()
        profile_id, cells = _cell_order(language_token)
        rule_run = _latest_run_dir(segmented_root, language_token, args.rule_method)
        llm_run = _latest_run_dir(segmented_root, language_token, args.llm_method)

        for method, run_dir in ((args.rule_method, rule_run), (args.llm_method, llm_run)):
            if run_dir is None:
                continue
            forms_path = run_dir / SEGMENTED_FORMS_FILENAME
            examples = _build_signature_examples(
                forms_path,
                cell_order=cells,
                examples_per_signature=args.examples_per_signature,
                seed=args.seed,
            )
            output = _write_csv(
                output_dir / f"{language_token}_{method}_signature_examples.csv",
                examples,
            )
            summary.append(
                {
                    "language": language_token,
                    "profile": profile_id,
                    "kind": "signature_examples",
                    "method": method,
                    "run_dir": _display_path(run_dir),
                    "output": _display_path(output),
                    "rows": int(len(examples)),
                    "signatures": int(examples["selected_signature"].nunique())
                    if "selected_signature" in examples.columns
                    else 0,
                }
            )

        if rule_run is None or llm_run is None:
            continue

        rule_forms = pd.read_csv(rule_run / SEGMENTED_FORMS_FILENAME)
        llm_forms = pd.read_csv(llm_run / SEGMENTED_FORMS_FILENAME)
        comparison_summary, differences = compare_segmented_form_tables(
            rule_forms,
            llm_forms,
            left_label=args.rule_method,
            right_label=args.llm_method,
        )

        for source_name, source_forms in (
            (args.rule_method, rule_forms),
            (args.llm_method, llm_forms),
        ):
            source_signatures = _build_signature_table(source_forms, cell_order=cells)
            sampled = sample_segmentation_differences_by_signature(
                differences,
                source_signatures,
                examples_per_signature=args.examples_per_signature,
                seed=args.seed,
            )
            output = _write_csv(
                output_dir
                / f"{language_token}_{args.rule_method}_vs_{args.llm_method}"
                / f"segmentation_differences_by_{source_name}_signature.csv",
                sampled,
            )
            summary.append(
                {
                    "language": language_token,
                    "profile": profile_id,
                    "kind": "segmentation_differences",
                    "sample_by_signature": source_name,
                    "left_run_dir": _display_path(rule_run),
                    "right_run_dir": _display_path(llm_run),
                    "output": _display_path(output),
                    "rows": int(len(sampled)),
                    "lexemes": int(sampled["lexeme"].nunique()) if not sampled.empty else 0,
                    "signatures": int(sampled["selected_signature"].nunique())
                    if "selected_signature" in sampled.columns
                    else 0,
                    **comparison_summary,
                }
            )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps({"outputs": summary}, indent=2), encoding="utf-8")
    print(f"Example datasets written under {output_dir}")
    print(f"Summary written: {summary_path}")


if __name__ == "__main__":  # pragma: no cover
    main()
