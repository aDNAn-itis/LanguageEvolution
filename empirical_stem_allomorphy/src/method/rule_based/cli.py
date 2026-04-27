from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

from dataset_io.output import (
    SEGMENTED_FORMS_FILENAME,
    resolve_run_output_file,
    write_run_metadata,
)
from paths import FIGURES_ROOT, STAGING_ROOT
from signatures import run_signature_pipeline
from dataset_io.staging import build_staging_dataset
from utils import (
    add_signature_plot_arguments,
    add_timestamp_argument,
    auto_stage_name,
    ensure_directory,
    positive_int,
)

from .languages import LANGUAGES, get_language_config, with_data_dir
from .pipeline import build_segmented_forms
from .stem_models import SegmentedStemModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rule-based stem segmentation export")
    parser.add_argument("--language", required=True, choices=sorted(LANGUAGES.keys()))
    parser.add_argument(
        "--output-forms",
        type=Path,
        help="Output segmented-forms CSV path (defaults to language-specific location)",
    )
    add_timestamp_argument(parser)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional Paralex dataset directory override (for staged/filtered datasets).",
    )
    parser.add_argument(
        "--auto-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically build/reuse a staging dataset when --data-dir is not provided.",
    )
    parser.add_argument(
        "--auto-signatures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically build stem_lexemes.csv and signature_distribution.csv.",
    )
    parser.add_argument(
        "--auto-plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically generate signature plots in figures/ when signatures are built.",
    )
    add_signature_plot_arguments(parser, include_title_prefix=False)
    parser.add_argument(
        "--signature-topk",
        type=positive_int,
        default=10,
        help="Top-K signature mass summary value.",
    )
    parser.add_argument("--pos", help="Part of speech to analyse (default depends on language)")
    parser.add_argument(
        "--slot-limit",
        type=positive_int,
        default=None,
        help="Maximum number of slots to keep (default: all fixed slots or 12 for auto-selected)",
    )
    parser.add_argument(
        "--max-lexemes",
        type=positive_int,
        help="Limit the number of lexemes in the output",
    )
    parser.add_argument(
        "--exclude-compounded",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For Paralex analysed_phon_form data: omit lexemes where every cell has at least one "
            "`+` (compound boundary in the analysis). Estonian uses SegmentedStemModel; other "
            "languages ignore this flag."
        ),
    )
    return parser


def _resolve_auto_stage_cells(
    fixed_slots: Optional[Sequence[str]],
    slot_limit: Optional[int],
) -> Optional[tuple[str, ...]]:
    if not fixed_slots:
        return None
    selected = tuple(fixed_slots)
    if slot_limit is not None and slot_limit >= 0:
        selected = selected[:slot_limit]
    return selected


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = get_language_config(args.language)
    if args.exclude_compounded:
        sm = config.stem_model
        if isinstance(sm, SegmentedStemModel):
            config = replace(
                config,
                stem_model=SegmentedStemModel(
                    sm.analysed_column,
                    reference_slot=sm.reference_slot,
                    exclude_compounded=True,
                ),
            )
        else:
            parser.error(
                "--exclude-compounded applies only to languages that use SegmentedStemModel (Estonian)."
            )
    effective_pos = args.pos or config.default_pos

    if args.data_dir is not None:
        source_data_dir = args.data_dir.expanduser().resolve()
        config = with_data_dir(config, source_data_dir)
    elif args.auto_stage:
        stage_cells = _resolve_auto_stage_cells(config.fixed_slots, args.slot_limit)
        stage_name = auto_stage_name(
            "rule_based",
            pos=effective_pos,
            cells=stage_cells,
        )
        stage_result = build_staging_dataset(
            input_dir=config.data_dir,
            name=stage_name,
            language=config.name,
            output_dir=STAGING_ROOT / config.name / stage_name,
            profile_id=None,
            cells=stage_cells,
            pos=effective_pos,
            lexemes_file=None,
            max_lexemes=None,
            allow_incomplete=False,
            overwrite=False,
            reuse_existing=True,
        )
        source_data_dir = stage_result.output_dir
        config = with_data_dir(config, source_data_dir)
        print(
            f"Auto staging {'reused' if stage_result.reused else 'created'}: "
            f"{source_data_dir}"
        )
    else:
        source_data_dir = config.data_dir

    resolved = resolve_run_output_file(
        language=config.name,
        method="rule_based",
        filename=SEGMENTED_FORMS_FILENAME,
        timestamp=args.timestamp,
        override=args.output_forms,
        adopt_override_language_method=False,
    )
    output_path, timestamp_token = resolved.path, resolved.timestamp

    result = build_segmented_forms(
        config,
        output_path,
        slot_limit=args.slot_limit,
        pos=effective_pos,
        max_lexemes=args.max_lexemes,
    )
    print(f"Language: {config.name}")
    print(f"Selected slots ({len(result.slots)}): {', '.join(result.slots)}")
    if len(result.slots) > 0:
        print(f"Analysed lexemes: {len(result.table) // len(result.slots)}")
    else:
        print("Analysed lexemes: 0")
    print(f"Form rows written: {len(result.table)}")
    print(f"Output written to {output_path}")

    metadata_path = write_run_metadata(
        output_path.parent,
        language=config.name,
        method="rule_based",
        timestamp=timestamp_token,
        source_data_dir=source_data_dir,
        source_file=output_path,
        extra={
            "slots": list(result.slots),
            "pos_filter": effective_pos,
            "max_lexemes": args.max_lexemes,
            "exclude_compounded": bool(args.exclude_compounded),
        },
    )
    print(f"Metadata written to {metadata_path}")

    if not args.auto_signatures:
        return

    effective_plot_dir = (
        ensure_directory(
            args.plot_dir or (FIGURES_ROOT / config.name / "rule_based" / timestamp_token)
        )
        if args.auto_plots
        else None
    )

    sig = run_signature_pipeline(
        input_forms_path=output_path,
        cell_order=tuple(result.slots) if result.slots else None,
        require_complete_paradigm=True,
        topk=args.signature_topk,
        plot_dir=effective_plot_dir,
        plot_format=args.plot_format,
        plot_dpi=args.plot_dpi,
        plot_top_n=args.plot_top_n,
        plot_label_style=args.plot_label_style,
        plot_label_box_size=args.plot_label_box_size,
        plot_title_prefix=config.name.replace("_", " ").title(),
    )
    print(f"Stem lexemes written: {sig.stem_lexemes_path}")
    print(f"Signature distribution written: {sig.distribution_path}")

    extra: dict[str, object] = {
        "signature_lexemes_seen": sig.build_result.lexemes_seen,
        "signature_lexemes_written": sig.build_result.lexemes_written,
        "signature_forms_processed": sig.build_result.forms_processed,
        "signature_summary": sig.summary,
    }

    if effective_plot_dir is not None:
        if sig.plotted_histogram:
            print(f"Histogram plot written: {sig.histogram_path}")
        if sig.plotted_cumulative:
            print(f"Cumulative plot written: {sig.cumulative_path}")
        if not (sig.plotted_histogram or sig.plotted_cumulative):
            print("matplotlib is not available; skipping plots")
        extra["plot_dir"] = str(effective_plot_dir)
        extra["histogram_plot"] = str(sig.histogram_path) if sig.plotted_histogram else None
        extra["cumulative_plot"] = str(sig.cumulative_path) if sig.plotted_cumulative else None

    write_run_metadata(
        output_path.parent,
        language=config.name,
        method="rule_based",
        timestamp=timestamp_token,
        extra=extra,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
