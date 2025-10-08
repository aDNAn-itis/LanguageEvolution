"""Shared utilities for logging, filesystem, and table IO.

These helpers centralize common patterns used across the pipeline modules so
that individual scripts can stay focused on their core logic.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, List, Optional, Sequence, Set

import pandas as pd


def configure_logging(verbose: bool) -> None:
    """Configure a consistent tab-separated log format across modules."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s\t%(message)s")


def ensure_parent(path: Path) -> None:
    """Ensure the parent directory of a file path exists."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV/TSV/Parquet table based on file suffix."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input file {path} does not exist")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".csv", ".tsv"}:
        sep = "," if path.suffix == ".csv" else "\t"
        return pd.read_csv(path, sep=sep)
    raise ValueError("Unsupported input format; use parquet, csv, or tsv")


def write_table(df: pd.DataFrame, out_path: Path) -> None:
    """Write a table to CSV/TSV/Parquet based on suffix and create parents."""
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        df.to_parquet(out_path, index=False)
    elif out_path.suffix in {".csv", ".tsv"}:
        sep = "," if out_path.suffix == ".csv" else "\t"
        df.to_csv(out_path, index=False, sep=sep)
    else:
        raise ValueError("Unsupported output format; use parquet, csv, or tsv")


def load_json_file(path: Optional[Path]) -> Optional[Any]:
    """Load JSON if a path is provided; return None when absent."""
    if path is None:
        return None
    json_path = Path(path).expanduser().resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file {json_path} not found")
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_list(raw: Sequence[str], universe: Set[str], name: str) -> List[str]:
    """Parse a list CLI arg allowing 'all' and validating against a universe."""
    requested: Set[str] = set()
    for item in raw:
        item_lower = item.lower()
        if item_lower == "all":
            return sorted(universe)
        if item_lower not in universe:
            raise ValueError(f"Unknown {name} '{item}' (valid: {sorted(universe)})")
        requested.add(item_lower)
    return sorted(requested) if requested else sorted(universe)


