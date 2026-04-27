#!/usr/bin/env python3
"""CLI wrapper for building filtered Paralex staging datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from dataset_io.staging import build_staging_dataset
from paradigms import add_profile_cell_arguments
from utils import positive_int


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a filtered Paralex staging dataset under data/staging "
            "that downstream methods can consume via --data-dir."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Input Paralex dataset directory",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Staging dataset name (directory name)",
    )
    parser.add_argument(
        "--language",
        default=None,
        help=(
            "Language token for default output path "
            "(default: inferred from --profile or input dir name)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory (default: data/staging/<language>/<name>)",
    )
    add_profile_cell_arguments(
        parser,
        profile_default=None,
        profile_help="Optional paradigm profile used for default/validated cell selection.",
        cells_help=(
            "Optional subset of cells to keep "
            "(kept in profile order when --profile is set)."
        ),
    )
    parser.add_argument(
        "--pos",
        type=str,
        default=None,
        help=(
            "Optional POS filter "
            "(applied on forms POS column if available, else lexemes POS column)."
        ),
    )
    parser.add_argument(
        "--lexemes-file",
        type=Path,
        default=None,
        help="Optional text file containing lexeme IDs (one per line) to keep.",
    )
    parser.add_argument(
        "--max-lexemes",
        type=positive_int,
        default=None,
        help="Optional cap on number of lexemes kept (after other filters).",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help=(
            "Keep lexemes missing some selected cells "
            "(default: require complete paradigms when cells are set)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force rebuilding the staging dataset even if a matching one already exists.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    result = build_staging_dataset(
        input_dir=args.input_dir,
        name=args.name,
        language=args.language,
        output_dir=args.output_dir,
        profile_id=args.profile,
        cells=args.cells,
        pos=args.pos,
        lexemes_file=args.lexemes_file,
        max_lexemes=args.max_lexemes,
        allow_incomplete=args.allow_incomplete,
        overwrite=args.overwrite,
        reuse_existing=True,
    )
    print(f"Input dataset: {args.input_dir.expanduser().resolve()}")
    print(f"Output dataset dir: {result.output_dir}")
    print(f"Forms rows: {result.forms_rows}")
    print(f"Cells rows: {result.cells_rows}")
    print(f"Lexeme rows: {result.lexeme_rows}")
    print(f"Package descriptor: {result.package_path}")
    print(f"Metadata: {result.metadata_path}")
    print(f"Reused existing: {result.reused}")


if __name__ == "__main__":  # pragma: no cover
    main()
