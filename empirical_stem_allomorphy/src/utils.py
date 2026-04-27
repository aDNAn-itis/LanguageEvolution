"""Shared utility helpers used across command and analysis modules."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import List, Optional, Sequence


def normalize_cli_token(value: str) -> str:
    """Normalize free-form text tokens for stable names/paths."""
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def ensure_directory(path: Path) -> Path:
    """Create and return a resolved directory path."""
    resolved = path.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def positive_int(value: str) -> int:
    """Parse a CLI integer that must be at least 1."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected an integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def parse_signature(value: object) -> List[int]:
    """Parse a canonical ``"0-1-2"`` signature string into a list of ints."""
    if isinstance(value, (list, tuple)):
        try:
            return [int(x) for x in value]
        except (TypeError, ValueError):
            return []
    if not value:
        return []
    try:
        return [int(part) for part in str(value).strip().split("-") if part]
    except ValueError:
        return []


def auto_stage_name(
    method_token: str,
    *,
    pos: Optional[str],
    cells: Optional[Sequence[str]],
) -> str:
    """Deterministic staging-dataset name for method auto-stage flows."""
    pos_token = normalize_cli_token(pos or "all")
    if not cells:
        return f"auto_{method_token}_{pos_token}_all_cells"
    key = ",".join(str(cell) for cell in cells)
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"auto_{method_token}_{pos_token}_cells{len(cells)}_{digest}"


def add_timestamp_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--timestamp`` argument used across segmentation CLIs."""
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Run timestamp token for canonical output layout (default: current UTC time).",
    )


def add_run_context_arguments(
    parser: argparse.ArgumentParser,
    *,
    language_help: str,
    method_help: str,
    timestamp_help: str,
) -> None:
    """Add shared canonical run-context arguments."""
    parser.add_argument("--language", type=str, default=None, help=language_help)
    parser.add_argument("--method", type=str, default=None, help=method_help)
    parser.add_argument("--timestamp", type=str, default=None, help=timestamp_help)


def add_signature_plot_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_title_prefix: bool,
) -> None:
    """Add common signature plotting arguments."""
    parser.add_argument("--plot-dir", type=Path, default=None, help="Output directory for plots")
    parser.add_argument("--plot-format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--plot-dpi", type=positive_int, default=150)
    parser.add_argument("--plot-label-style", choices=("text", "boxes"), default="boxes")
    parser.add_argument("--plot-label-box-size", type=positive_int, default=6)
    parser.add_argument("--plot-top-n", type=positive_int, default=10)
    if include_title_prefix:
        parser.add_argument("--title-prefix", default=None, help="Optional title prefix for plots")
