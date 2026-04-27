"""Paralex data-package contract and validation helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


REQUIRED_RESOURCE_NAMES: tuple[str, ...] = ("forms", "cells", "lexemes")

FORMS_REQUIRED_COLUMNS: tuple[str, ...] = ("lexeme", "cell", "phon_form")
CELLS_REQUIRED_COLUMNS: tuple[str, ...] = ("cell_id",)
LEXEMES_REQUIRED_COLUMNS: tuple[str, ...] = ("lexeme_id",)


@dataclass(frozen=True)
class ParalexDatasetFiles:
    """Resolved resource paths for a Paralex dataset directory."""

    data_dir: Path
    package_path: Path
    forms_path: Path
    cells_path: Path
    lexemes_path: Path


def _read_package_payload(package_path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(package_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Failed to parse Paralex package descriptor {package_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Paralex package descriptor is not a JSON object: {package_path}")
    return payload


def _resolve_resource_map(
    package_path: Path,
    payload: Mapping[str, Any],
) -> Dict[str, Path]:
    resources = payload.get("resources")
    if not isinstance(resources, list):
        raise ValueError(f"Paralex package descriptor missing 'resources' list: {package_path}")

    resolved: Dict[str, Path] = {}
    for resource in resources:
        if not isinstance(resource, Mapping):
            continue
        name = str(resource.get("name") or "").strip()
        rel_path = str(resource.get("path") or "").strip()
        if not name or not rel_path:
            continue
        resolved[name] = (package_path.parent / rel_path).resolve()
    return resolved


def discover_paralex_dataset_files(data_dir: Path) -> ParalexDatasetFiles:
    """Resolve canonical forms/cells/lexemes resources from a Paralex data package."""
    root = data_dir.expanduser().resolve()
    package_candidates = sorted(root.glob("*package.json"))
    if not package_candidates:
        raise FileNotFoundError(
            f"No Paralex package descriptor (*package.json) found in {root}"
        )
    if len(package_candidates) > 1:
        options = ", ".join(path.name for path in package_candidates)
        raise ValueError(
            f"Expected one Paralex package descriptor in {root}, found: {options}"
        )

    package_path = package_candidates[0]
    payload = _read_package_payload(package_path)
    resource_map = _resolve_resource_map(package_path, payload)

    missing_resources = [
        name for name in REQUIRED_RESOURCE_NAMES if name not in resource_map
    ]
    if missing_resources:
        missing = ", ".join(missing_resources)
        raise ValueError(
            f"Paralex package {package_path.name} is missing required resources: {missing}"
        )

    forms_path = resource_map["forms"]
    cells_path = resource_map["cells"]
    lexemes_path = resource_map["lexemes"]
    for name, path in (
        ("forms", forms_path),
        ("cells", cells_path),
        ("lexemes", lexemes_path),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Paralex resource '{name}' points to missing file: {path}"
            )

    return ParalexDatasetFiles(
        data_dir=root,
        package_path=package_path,
        forms_path=forms_path,
        cells_path=cells_path,
        lexemes_path=lexemes_path,
    )


def assert_required_columns(
    path: Path,
    required_columns: Sequence[str],
    *,
    table_name: str,
) -> None:
    """Assert that required columns are present in a CSV table."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {path}")
        columns = {str(name).strip() for name in reader.fieldnames}
    missing = [column for column in required_columns if column not in columns]
    if missing:
        expected = ", ".join(required_columns)
        found = ", ".join(sorted(columns))
        raise ValueError(
            f"Paralex {table_name} table missing required columns ({expected}) at {path}. "
            f"Found columns: {found}"
        )


def validate_paralex_dataset(data_dir: Path) -> ParalexDatasetFiles:
    """Resolve a Paralex package and validate required table headers."""
    files = discover_paralex_dataset_files(data_dir)
    assert_required_columns(
        files.forms_path,
        FORMS_REQUIRED_COLUMNS,
        table_name="forms",
    )
    assert_required_columns(
        files.cells_path,
        CELLS_REQUIRED_COLUMNS,
        table_name="cells",
    )
    assert_required_columns(
        files.lexemes_path,
        LEXEMES_REQUIRED_COLUMNS,
        table_name="lexemes",
    )
    return files
