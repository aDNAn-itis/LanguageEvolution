"""Generic stem-signature construction from normalized segmented datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dataset_io.output import SIGNATURE_DISTRIBUTION_FILENAME, STEM_LEXEMES_FILENAME
from dataset_io.segmented import (
    canonical_signature_from_stems,
    read_csv_rows,
    stem_inventory_string,
    write_segmented_lexemes,
)


@dataclass(frozen=True)
class SignatureBuildResult:
    """Summary of a signature-building run."""

    lexemes_seen: int
    lexemes_written: int
    forms_processed: int


def _ordered_cells(
    rows: Sequence[Mapping[str, str]],
    cell_order: Optional[Sequence[str]],
) -> List[str]:
    if not cell_order:
        return sorted({str(row.get("cell", "")).strip() for row in rows if row.get("cell")})
    present = {str(row.get("cell", "")).strip() for row in rows if row.get("cell")}
    ordered = [cell for cell in cell_order if cell in present]
    ordered.extend(sorted(cell for cell in present if cell not in set(cell_order)))
    return ordered


def build_signature_tables(
    rows: Sequence[Mapping[str, str]],
    *,
    cell_order: Optional[Sequence[str]] = None,
    require_complete_paradigm: bool = True,
) -> Tuple[List[Dict[str, str]], SignatureBuildResult]:
    """Build per-lexeme signature rows from normalized segmented-form rows."""
    grouped: Dict[str, List[Mapping[str, str]]] = {}
    for row in rows:
        lexeme = str(row.get("lexeme", "")).strip()
        cell = str(row.get("cell", "")).strip()
        if not lexeme or not cell:
            continue
        grouped.setdefault(lexeme, []).append(row)

    per_lexeme_rows: List[Dict[str, str]] = []
    lexemes_written = 0
    forms_processed = 0

    for lexeme, lexeme_rows in grouped.items():
        by_cell: Dict[str, Mapping[str, str]] = {}
        for row in lexeme_rows:
            cell = str(row.get("cell", "")).strip()
            if cell and cell not in by_cell:
                by_cell[cell] = row

        ordered_cells = _ordered_cells(lexeme_rows, cell_order)
        if require_complete_paradigm and cell_order:
            if any(cell not in by_cell for cell in cell_order):
                continue

        if not ordered_cells:
            continue

        ordered_rows = [by_cell[cell] for cell in ordered_cells if cell in by_cell]
        stems = [
            str(row.get("stem") or row.get("surface_form") or "").strip()
            for row in ordered_rows
        ]
        signature, _, stem_examples = canonical_signature_from_stems(stems)

        forms_processed += len(ordered_rows)
        per_lexeme_rows.append(
            {
                "lexeme": lexeme,
                "num_stems": str(len(stem_examples)),
                "signature": signature,
                "stem_inventory": stem_inventory_string(stem_examples),
            }
        )
        lexemes_written += 1

    result = SignatureBuildResult(
        lexemes_seen=len(grouped),
        lexemes_written=lexemes_written,
        forms_processed=forms_processed,
    )
    return per_lexeme_rows, result


def build_signatures_from_csv(
    input_forms_path: Path,
    output_lexemes_path: Path,
    *,
    cell_order: Optional[Sequence[str]] = None,
    require_complete_paradigm: bool = True,
) -> SignatureBuildResult:
    """Load normalized segmented rows and write signature tables."""
    input_forms_path = input_forms_path.expanduser().resolve()
    if not input_forms_path.exists():
        raise FileNotFoundError(f"Segmented forms CSV not found: {input_forms_path}")

    rows = read_csv_rows(input_forms_path)
    lexeme_rows, result = build_signature_tables(
        rows,
        cell_order=cell_order,
        require_complete_paradigm=require_complete_paradigm,
    )
    write_segmented_lexemes(output_lexemes_path, lexeme_rows)
    return result


@dataclass(frozen=True)
class SignaturePipelineResult:
    """Outputs from a full signature + distribution pipeline run."""

    stem_lexemes_path: Path
    distribution_path: Path
    build_result: SignatureBuildResult
    summary: dict
    distribution: Any
    histogram_path: Optional[Path] = None
    cumulative_path: Optional[Path] = None
    plotted_histogram: bool = False
    plotted_cumulative: bool = False


def run_signature_pipeline(
    *,
    input_forms_path: Path,
    cell_order: Optional[Sequence[str]] = None,
    require_complete_paradigm: bool = True,
    topk: int = 10,
    plot_dir: Optional[Path] = None,
    plot_format: str = "png",
    plot_dpi: int = 150,
    plot_top_n: int = 20,
    plot_label_style: str = "boxes",
    plot_label_box_size: int = 6,
    plot_title_prefix: Optional[str] = None,
) -> SignaturePipelineResult:
    """Build signatures and distribution from a segmented-forms CSV.

    Writes ``stem_lexemes.csv`` and ``signature_distribution.csv`` alongside
    *input_forms_path*. When *plot_dir* is given, also renders histogram and
    cumulative plots.
    """
    import pandas as pd
    from analysis import compute_signature_statistics

    stem_lexemes_path = input_forms_path.parent / STEM_LEXEMES_FILENAME
    build_result = build_signatures_from_csv(
        input_forms_path=input_forms_path,
        output_lexemes_path=stem_lexemes_path,
        cell_order=cell_order,
        require_complete_paradigm=require_complete_paradigm,
    )
    distribution_path = input_forms_path.parent / SIGNATURE_DISTRIBUTION_FILENAME
    table = pd.read_csv(stem_lexemes_path)
    summary, distribution = compute_signature_statistics(
        table, signature_column="signature", topk=topk,
    )
    distribution.to_csv(distribution_path, index=False)

    histogram_path: Optional[Path] = None
    cumulative_path: Optional[Path] = None
    plotted_hist = False
    plotted_cum = False
    if plot_dir is not None:
        from plots import plot_signature_distribution

        histogram_path, cumulative_path, plotted_hist, plotted_cum = plot_signature_distribution(
            distribution=distribution,
            plot_dir=plot_dir,
            plot_format=plot_format,
            plot_dpi=plot_dpi,
            plot_top_n=plot_top_n,
            plot_label_style=plot_label_style,
            plot_label_box_size=plot_label_box_size,
            title_prefix=plot_title_prefix or input_forms_path.stem,
        )

    return SignaturePipelineResult(
        stem_lexemes_path=stem_lexemes_path,
        distribution_path=distribution_path,
        build_result=build_result,
        summary=summary,
        distribution=distribution,
        histogram_path=histogram_path,
        cumulative_path=cumulative_path,
        plotted_histogram=plotted_hist,
        plotted_cumulative=plotted_cum,
    )
