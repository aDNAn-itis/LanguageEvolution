"""Shared dataset discovery and sanitized form loading."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .paralex import validate_paralex_dataset


@dataclass(frozen=True)
class FormRecord:
    """Canonical row used by method-specific pipelines."""

    lexeme: str
    cell: str
    phon_form: str
    lemma: str
    orth_form: str = ""


def _row_value(row: Mapping[str, str], candidates: Sequence[str]) -> str:
    for candidate in candidates:
        needle = candidate.lower()
        for field, value in row.items():
            if field.lower() != needle:
                continue
            text = str(value or "").strip()
            if text:
                return text
    return ""


def _load_lemma_lookup(
    lexemes_path: Path,
    *,
    lemma_field_candidates: Sequence[str],
) -> Dict[str, str]:
    lemma_map: Dict[str, str] = {}
    with lexemes_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            lexeme = str(row.get("lexeme_id", "")).strip()
            if not lexeme:
                continue
            lemma = _row_value(row, lemma_field_candidates)
            if lemma:
                lemma_map[lexeme] = lemma
    return lemma_map


def load_form_records(
    data_dir: Path,
    *,
    allowed_cells: Optional[Sequence[str]] = None,
    require_complete_paradigm: bool = False,
    lemma_field_candidates: Sequence[str] = ("lemma", "label"),
) -> List[FormRecord]:
    """Load and sanitize forms from a Paralex-style dataset directory."""
    data_dir = data_dir.expanduser().resolve()
    files = validate_paralex_dataset(data_dir)
    forms_path = files.forms_path
    lexemes_path = files.lexemes_path

    allowed = set(allowed_cells or [])
    order_lookup = {cell: idx for idx, cell in enumerate(allowed_cells or ())}
    lemma_map = _load_lemma_lookup(
        lexemes_path,
        lemma_field_candidates=lemma_field_candidates,
    )

    rows: List[FormRecord] = []
    seen_pairs: set[Tuple[str, str]] = set()
    skipped = 0

    with forms_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            lexeme = str(row.get("lexeme", "")).strip()
            cell = str(row.get("cell", "")).strip()
            phon_form = str(row.get("phon_form", "")).strip()
            orth_form = str(row.get("orth_form", "")).strip()

            if not lexeme or not cell or not phon_form:
                skipped += 1
                continue
            if phon_form == "#DEF#":
                skipped += 1
                continue
            if allowed and cell not in allowed:
                continue

            key = (lexeme, cell)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            lemma = lemma_map.get(lexeme, lexeme)
            rows.append(
                FormRecord(
                    lexeme=lexeme,
                    cell=cell,
                    phon_form=phon_form,
                    lemma=lemma,
                    orth_form=orth_form,
                )
            )

    if skipped:
        print(f"Warning: skipped {skipped} malformed form rows from {forms_path.name}")

    if require_complete_paradigm and allowed:
        by_lexeme: Dict[str, set[str]] = {}
        for item in rows:
            by_lexeme.setdefault(item.lexeme, set()).add(item.cell)
        complete = {lex for lex, cells in by_lexeme.items() if cells >= allowed}
        before = len(rows)
        rows = [item for item in rows if item.lexeme in complete]
        removed = before - len(rows)
        if removed:
            print(
                "Info: filtered "
                f"{removed} rows from incomplete paradigms "
                f"(required {len(allowed)} cells)"
            )

    def _sort_key(item: FormRecord) -> Tuple[str, int, str]:
        order_idx = order_lookup.get(item.cell, len(order_lookup))
        return (item.lexeme, order_idx, item.cell)

    rows.sort(key=_sort_key)
    return rows


def group_records_by_lexeme(records: Iterable[FormRecord]) -> Dict[str, List[FormRecord]]:
    """Group form records by lexeme while preserving row order."""
    grouped: Dict[str, List[FormRecord]] = {}
    for record in records:
        grouped.setdefault(record.lexeme, []).append(record)
    return grouped
