"""Shared segmented dataset schema + CSV writing helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from utils import ensure_directory


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    """Read a CSV file into a list of dicts; returns [] if the file is missing."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def row_key(row: Mapping[str, Any]) -> Tuple[str, str]:
    """Extract a normalized ``(lexeme, cell)`` pair from a row mapping."""
    lexeme = str(row.get("lexeme", "")).strip()
    cell = str(row.get("cell", "")).strip()
    return lexeme, cell


def completed_lexemes_from_rows(
    rows: Sequence[Mapping[str, Any]],
    required_cells: Sequence[str],
) -> set[str]:
    """Return lexemes that have all *required_cells* present in *rows*."""
    required = set(required_cells)
    by_lexeme: Dict[str, set[str]] = {}
    for r in rows:
        lexeme, cell = row_key(r)
        if not lexeme or not cell:
            continue
        by_lexeme.setdefault(lexeme, set()).add(cell)
    return {lex for lex, cells in by_lexeme.items() if cells >= required}


SEGMENTED_FORM_SEGMENTATION_COLUMNS: Tuple[str, ...] = (
    "lexeme",
    "cell",
    "surface_form",
    "stem",
    "suffix",
)


SEGMENTED_LEXEME_COLUMNS: Tuple[str, ...] = (
    "lexeme",
    "num_stems",
    "signature",
    "stem_inventory",
)


def canonical_signature_from_stems(
    stems: Sequence[str],
) -> Tuple[str, List[int], Dict[int, str]]:
    """Encode a canonical first-occurrence stem signature."""
    stem_to_id: Dict[str, int] = {}
    id_to_stem: Dict[int, str] = {}
    signature_ids: List[int] = []
    for raw_stem in stems:
        stem = str(raw_stem or "").strip()
        if stem not in stem_to_id:
            next_id = len(stem_to_id)
            stem_to_id[stem] = next_id
            id_to_stem[next_id] = stem
        signature_ids.append(stem_to_id[stem])
    signature = "-".join(str(idx) for idx in signature_ids)
    return signature, signature_ids, id_to_stem


def stem_inventory_string(stem_examples: Mapping[int, str]) -> str:
    """Render ``id:stem`` inventory string."""
    return " | ".join(
        f"{stem_id}:{stem_examples[stem_id]}"
        for stem_id in sorted(stem_examples)
    )


def _write_rows(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: str(row.get(field, "") or "") for field in fieldnames})


def write_segmented_forms(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write segmented-form rows using the canonical column schema."""
    _write_rows(path, SEGMENTED_FORM_SEGMENTATION_COLUMNS, rows)


def write_segmented_lexemes(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write segmented-lexeme rows."""
    _write_rows(path, SEGMENTED_LEXEME_COLUMNS, rows)
