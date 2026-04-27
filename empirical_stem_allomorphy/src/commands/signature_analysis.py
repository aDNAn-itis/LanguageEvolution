#!/usr/bin/env python3
"""Generic signature distribution stats + plotting CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from analysis import compute_signature_statistics
from dataset_io.output import (
    SIGNATURE_DISTRIBUTION_FILENAME,
    resolve_run_output_from_input,
    write_run_metadata,
)
from utils import (
    add_run_context_arguments,
    add_signature_plot_arguments,
    ensure_directory,
    positive_int,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze signature CSVs with shared stats and plotting code",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input signature CSV path")
    parser.add_argument("--signature-column", default="signature", help="Signature column name")
    parser.add_argument(
        "--topk",
        type=positive_int,
        default=10,
        help="Top-K mass to report",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Summary JSON output path",
    )
    parser.add_argument(
        "--distribution-output",
        type=Path,
        default=None,
        help="Distribution CSV output path",
    )
    add_run_context_arguments(
        parser,
        language_help=(
            "Language token used for canonical distribution output "
            "when it cannot be inferred."
        ),
        method_help="Method token used for canonical output path when it cannot be inferred.",
        timestamp_help=(
            "Run timestamp token for canonical output layout "
            "(default: inferred or current UTC time)."
        ),
    )
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Skip writing summary/distribution files",
    )
    parser.add_argument("--skip-plots", action="store_true", help="Skip plotting")
    add_signature_plot_arguments(parser, include_title_prefix=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = args.input.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input signature CSV not found: {input_path}")

    summary = {}
    dist = None

    if not args.skip_stats:
        resolved_output = resolve_run_output_from_input(
            input_path=input_path,
            filename=SIGNATURE_DISTRIBUTION_FILENAME,
            method_suffix="_stem_lexemes",
            explicit_language=(args.language or "").strip().lower(),
            explicit_method=(args.method or "").strip().lower(),
            explicit_timestamp=args.timestamp,
            override=args.distribution_output,
            bare_method_stem="stem_lexemes",
            fallback_language=input_path.parent.name.lower(),
            require_language_method=True,
        )
        distribution_path = resolved_output.path
        language_token = resolved_output.language
        method_token = resolved_output.method
        timestamp_token = resolved_output.timestamp
        table = pd.read_csv(input_path)
        summary, dist = compute_signature_statistics(
            table, signature_column=args.signature_column, topk=args.topk,
        )
        dist.to_csv(distribution_path, index=False)
        print(f"Distribution written to {distribution_path}")

        if args.summary_output is not None:
            resolved_summary = args.summary_output.expanduser().resolve()
            ensure_directory(resolved_summary.parent)
            resolved_summary.write_text(
                json.dumps(dict(summary), indent=2), encoding="utf-8",
            )
            print(f"Summary written to {resolved_summary}")

        metadata_path = write_run_metadata(
            distribution_path.parent,
            language=language_token,
            method=method_token,
            timestamp=timestamp_token,
            source_file=distribution_path,
            extra={
                "input_signature_path": str(input_path),
                "signature_column": args.signature_column,
                "topk": args.topk,
                "num_signatures": int(len(dist)),
            },
        )
        print(f"Metadata written to {metadata_path}")

    if not args.skip_plots:
        from plots import plot_signature_distribution

        if dist is None:
            table = pd.read_csv(input_path)
            _, dist = compute_signature_statistics(
                table, signature_column=args.signature_column, topk=args.topk,
            )

        plot_dir = ensure_directory(args.plot_dir or (input_path.parent / "figs"))
        base = args.title_prefix or input_path.stem
        histogram_path, cumulative_path, plotted_hist, plotted_cum = plot_signature_distribution(
            distribution=dist,
            plot_dir=plot_dir,
            plot_format=args.plot_format,
            plot_dpi=args.plot_dpi,
            plot_top_n=args.plot_top_n,
            plot_label_style=args.plot_label_style,
            plot_label_box_size=args.plot_label_box_size,
            title_prefix=base,
        )
        if plotted_hist:
            print(f"Histogram plot written to {histogram_path}")
        if plotted_cum:
            print(f"Cumulative plot written to {cumulative_path}")
        if not (plotted_hist or plotted_cum):
            print("matplotlib is not available; skipping plots")


if __name__ == "__main__":  # pragma: no cover
    main()
