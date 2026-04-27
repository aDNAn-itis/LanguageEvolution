"""Shared staging-dataset construction helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .paralex import discover_paralex_dataset_files
from paradigms import resolve_profile_cells
from paths import STAGING_ROOT
from utils import ensure_directory, normalize_cli_token


@dataclass(frozen=True)
class StagingBuildResult:
    """Summary for a staging dataset build/reuse operation."""

    output_dir: Path
    forms_path: Path
    cells_path: Path
    lexemes_path: Path
    package_path: Path
    metadata_path: Path
    forms_rows: int
    cells_rows: int
    lexeme_rows: int
    reused: bool


def _normalize_language(value: str) -> str:
    token = normalize_cli_token(value)
    if not token:
        raise ValueError("Language token must be non-empty")
    return token


def _normalize_name(value: str) -> str:
    token = str(value or "").strip().replace(" ", "_")
    if not token:
        raise ValueError("Output name must be non-empty")
    return token


def _pos_column(columns: Sequence[str]) -> Optional[str]:
    normalized = {str(name).lower(): str(name) for name in columns}
    for candidate in ("pos", "post", "part_of_speech"):
        if candidate in normalized:
            return normalized[candidate]
    return None


def _require_columns(table: pd.DataFrame, required: Sequence[str], *, label: str) -> None:
    missing = [column for column in required if column not in table.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"{label} is missing required columns: {missing_text}")


def _load_lexeme_keep_set(path: Path) -> set[str]:
    with path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def _build_minimal_package_payload(
    source_package: dict,
    *,
    package_name: str,
    forms_name: str,
    cells_name: str,
    lexemes_name: str,
) -> dict:
    title_source = source_package.get("title") or source_package.get("name") or package_name
    payload = {
        "name": package_name,
        "title": f"Staging subset: {title_source}",
        "resources": [
            {"name": "forms", "path": forms_name},
            {"name": "cells", "path": cells_name},
            {"name": "lexemes", "path": lexemes_name},
        ],
    }
    for field in ("licenses", "languages_iso639", "paralex-version"):
        if field in source_package:
            payload[field] = source_package[field]
    return payload


def _filters_payload(
    *,
    input_data_dir: Path,
    profile_id: Optional[str],
    language: str,
    cells: Optional[Sequence[str]],
    pos: Optional[str],
    lexemes_file: Optional[Path],
    allow_incomplete: bool,
    max_lexemes: Optional[int],
) -> dict:
    return {
        "input_data_dir": str(input_data_dir),
        "profile": profile_id,
        "language": language,
        "cells_filter": list(cells) if cells is not None else None,
        "pos_filter": pos,
        "exclude_defective_forms": True,
        "lexemes_file": (
            str(lexemes_file.expanduser().resolve())
            if lexemes_file is not None
            else None
        ),
        "allow_incomplete": bool(allow_incomplete),
        "max_lexemes": max_lexemes,
    }


def _can_reuse_existing(
    metadata_path: Path,
    expected_filters: dict,
) -> Optional[StagingBuildResult]:
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(metadata, dict):
        return None
    for key, value in expected_filters.items():
        if metadata.get(key) != value:
            return None
    rows = metadata.get("rows_written")
    if not isinstance(rows, dict):
        return None
    output_dir = Path(metadata.get("output_data_dir", "")).expanduser().resolve()
    forms_path = output_dir / "forms.csv"
    cells_path = output_dir / "cells.csv"
    lexemes_path = output_dir / "lexemes.csv"
    package_path = output_dir / "package.json"
    expected_paths = (forms_path, cells_path, lexemes_path, package_path)
    if not all(path.exists() for path in expected_paths):
        return None
    return StagingBuildResult(
        output_dir=output_dir,
        forms_path=forms_path,
        cells_path=cells_path,
        lexemes_path=lexemes_path,
        package_path=package_path,
        metadata_path=metadata_path,
        forms_rows=int(rows.get("forms", 0)),
        cells_rows=int(rows.get("cells", 0)),
        lexeme_rows=int(rows.get("lexemes", 0)),
        reused=True,
    )


def build_staging_dataset(
    *,
    input_dir: Path,
    name: str,
    language: Optional[str] = None,
    output_dir: Optional[Path] = None,
    profile_id: Optional[str] = None,
    cells: Optional[Sequence[str]] = None,
    pos: Optional[str] = None,
    lexemes_file: Optional[Path] = None,
    max_lexemes: Optional[int] = None,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    reuse_existing: bool = True,
) -> StagingBuildResult:
    """Build (or reuse) a filtered Paralex staging dataset."""
    files = discover_paralex_dataset_files(input_dir.expanduser().resolve())
    source_payload = json.loads(files.package_path.read_text(encoding="utf-8"))

    profile, selected_cells = resolve_profile_cells(profile_id, cells)

    language_token = (
        (language or "").strip().lower()
        or (profile.language if profile is not None else "")
        or files.data_dir.name.lower()
    )
    language_token = _normalize_language(language_token)
    name_token = _normalize_name(name)

    output_data_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else (STAGING_ROOT / language_token / name_token).resolve()
    )
    ensure_directory(output_data_dir)

    forms_path = output_data_dir / "forms.csv"
    cells_path = output_data_dir / "cells.csv"
    lexemes_path = output_data_dir / "lexemes.csv"
    package_path = output_data_dir / "package.json"
    metadata_path = output_data_dir / "staging_metadata.json"

    expected_filters = _filters_payload(
        input_data_dir=files.data_dir,
        profile_id=profile.profile_id if profile is not None else None,
        language=language_token,
        cells=selected_cells,
        pos=pos,
        lexemes_file=lexemes_file,
        allow_incomplete=allow_incomplete,
        max_lexemes=max_lexemes,
    )

    if reuse_existing and not overwrite:
        reused = _can_reuse_existing(metadata_path, expected_filters)
        if reused is not None:
            return reused

    forms = pd.read_csv(files.forms_path, dtype=str, keep_default_na=False)
    cells_table = pd.read_csv(files.cells_path, dtype=str, keep_default_na=False)
    lexemes = pd.read_csv(files.lexemes_path, dtype=str, keep_default_na=False)
    _require_columns(forms, ("lexeme", "cell"), label="forms")
    _require_columns(cells_table, ("cell_id",), label="cells")
    _require_columns(lexemes, ("lexeme_id",), label="lexemes")

    if "phon_form" in forms.columns:
        forms = forms[forms["phon_form"].astype(str).str.strip() != "#DEF#"].copy()

    if selected_cells:
        allowed_cells = set(selected_cells)
        forms = forms[forms["cell"].isin(allowed_cells)].copy()
        cells_table = cells_table[cells_table["cell_id"].isin(allowed_cells)].copy()

    if pos:
        forms_pos_col = _pos_column(forms.columns.tolist())
        lexemes_pos_col = _pos_column(lexemes.columns.tolist())
        if forms_pos_col is not None:
            forms = forms[forms[forms_pos_col] == pos].copy()
        elif lexemes_pos_col is not None:
            keep_lexemes = set(lexemes[lexemes[lexemes_pos_col] == pos]["lexeme_id"].tolist())
            forms = forms[forms["lexeme"].isin(keep_lexemes)].copy()
        else:
            print(
                "Warning: --pos filter requested but no POS column found in forms or lexemes; "
                "keeping all rows."
            )

    if lexemes_file is not None:
        keep = _load_lexeme_keep_set(lexemes_file)
        forms = forms[forms["lexeme"].isin(keep)].copy()

    forms = forms.sort_values(["lexeme", "cell"], ascending=[True, True])
    forms = forms.drop_duplicates(subset=["lexeme", "cell"], keep="first")

    if selected_cells and not allow_incomplete:
        required = set(selected_cells)
        lexeme_to_cells = forms.groupby("lexeme")["cell"].apply(lambda s: set(s.tolist()))
        complete = {lexeme for lexeme, seen in lexeme_to_cells.items() if seen >= required}
        forms = forms[forms["lexeme"].isin(complete)].copy()

    selected_lexemes = sorted(set(forms["lexeme"].tolist()))
    if max_lexemes is not None:
        selected_lexemes = selected_lexemes[: max_lexemes]
        forms = forms[forms["lexeme"].isin(selected_lexemes)].copy()

    lexemes = lexemes[lexemes["lexeme_id"].isin(selected_lexemes)].copy()
    selected_cells_set = sorted(set(forms["cell"].tolist()))
    cells_table = cells_table[cells_table["cell_id"].isin(selected_cells_set)].copy()

    forms.to_csv(forms_path, index=False)
    cells_table.to_csv(cells_path, index=False)
    lexemes.to_csv(lexemes_path, index=False)

    package_payload = _build_minimal_package_payload(
        source_payload,
        package_name=name_token,
        forms_name=forms_path.name,
        cells_name=cells_path.name,
        lexemes_name=lexemes_path.name,
    )
    package_path.write_text(json.dumps(package_payload, indent=2), encoding="utf-8")

    metadata = {
        **expected_filters,
        "output_data_dir": str(output_data_dir),
        "rows_written": {
            "forms": int(len(forms)),
            "cells": int(len(cells_table)),
            "lexemes": int(len(lexemes)),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return StagingBuildResult(
        output_dir=output_data_dir,
        forms_path=forms_path,
        cells_path=cells_path,
        lexemes_path=lexemes_path,
        package_path=package_path,
        metadata_path=metadata_path,
        forms_rows=int(len(forms)),
        cells_rows=int(len(cells_table)),
        lexeme_rows=int(len(lexemes)),
        reused=False,
    )
