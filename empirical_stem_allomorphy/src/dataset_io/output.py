"""Shared segmented run-directory layout + metadata helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from paths import SEGMENTED_ROOT
from utils import ensure_directory, normalize_cli_token


RUN_METADATA_FILENAME = "run_metadata.json"
SEGMENTED_FORMS_FILENAME = "segmented_forms.csv"
STEM_LEXEMES_FILENAME = "stem_lexemes.csv"
SIGNATURE_DISTRIBUTION_FILENAME = "signature_distribution.csv"
TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"
_TIMESTAMP_PATTERN = re.compile(r"^\d{8}T\d{6}Z$", re.IGNORECASE)


def make_run_timestamp(now: Optional[datetime] = None) -> str:
    """Return a UTC timestamp token suitable for run-directory names."""
    moment = now or datetime.now(timezone.utc)
    return moment.astimezone(timezone.utc).strftime(TIMESTAMP_FORMAT)


def _normalize_text_token(value: str, *, label: str) -> str:
    token = normalize_cli_token(value)
    if not token:
        raise ValueError(f"Expected non-empty {label}")
    return token


def _normalize_timestamp(value: str) -> str:
    token = str(value or "").strip().upper()
    if not token:
        raise ValueError("Expected non-empty timestamp")
    if _TIMESTAMP_PATTERN.fullmatch(token) is None:
        raise ValueError(
            f"Timestamp must match {TIMESTAMP_FORMAT} (got: {value!r})"
        )
    return token


def build_run_file_path(
    *,
    language: str,
    method: str,
    timestamp: str,
    filename: str,
    root: Path = SEGMENTED_ROOT,
) -> Path:
    """Return ``data/segmented/<language>/<method>/<timestamp>/<filename>``."""
    run_dir = (
        root.expanduser().resolve()
        / _normalize_text_token(language, label="language")
        / _normalize_text_token(method, label="method")
        / _normalize_timestamp(timestamp)
    )
    return run_dir / str(filename).strip()


@dataclass(frozen=True)
class SegmentedRunContext:
    """Parsed language/method/timestamp for a path under ``SEGMENTED_ROOT``."""

    language: str
    method: str
    timestamp: str


@dataclass(frozen=True)
class ResolvedRunOutputPath:
    """Resolved output path + effective run tokens."""

    path: Path
    language: str
    method: str
    timestamp: str


def parse_segmented_run_context(
    path: Path,
    *,
    root: Path = SEGMENTED_ROOT,
) -> Optional[SegmentedRunContext]:
    """Parse ``<language>/<method>/<timestamp>`` from a path under ``SEGMENTED_ROOT``."""
    candidate = path.expanduser().resolve()
    root_dir = root.expanduser().resolve()
    try:
        relative = candidate.relative_to(root_dir)
    except ValueError:
        return None

    parts = relative.parts
    min_parts = 4 if candidate.suffix else 3
    if len(parts) < min_parts:
        return None
    timestamp = str(parts[2]).upper()
    if _TIMESTAMP_PATTERN.fullmatch(timestamp) is None:
        return None
    return SegmentedRunContext(
        language=str(parts[0]),
        method=str(parts[1]),
        timestamp=timestamp,
    )


def _infer_language_method_from_path(
    path: Path,
    *,
    known_methods: Sequence[str] = ("rule_based", "llm"),
) -> tuple[str, str]:
    """Infer language/method from legacy path segments."""
    parts = [part.lower() for part in path.parts]
    method_set = {token.replace("-", "_") for token in known_methods}
    for idx, part in enumerate(parts):
        normalized = part.replace("-", "_")
        if normalized not in method_set:
            continue
        language = parts[idx + 1] if idx + 1 < len(parts) else ""
        return language, normalized
    return "", ""


def _infer_method_prefix_from_filename(
    path: Path,
    *,
    suffix: str,
    bare_stem: str = "",
) -> str:
    """Infer method prefix from filenames like ``<method>_<suffix>``."""
    stem = path.stem
    if bare_stem and stem == bare_stem:
        return ""
    if stem.endswith(suffix):
        token = stem[: -len(suffix)]
        if token:
            return token
    return ""


def resolve_run_output_file(
    *,
    language: str,
    method: str,
    filename: str,
    timestamp: Optional[str] = None,
    override: Optional[Path] = None,
    root: Path = SEGMENTED_ROOT,
    adopt_override_language_method: bool = True,
) -> ResolvedRunOutputPath:
    """Resolve canonical output path with optional override context parsing."""
    language_token = str(language or "").strip().lower()
    method_token = str(method or "").strip().lower()
    timestamp_token = str(timestamp or "").strip() or make_run_timestamp()

    if override is not None:
        output_path = override.expanduser().resolve()
        context = parse_segmented_run_context(output_path, root=root)
        if context is not None:
            timestamp_token = context.timestamp
            if adopt_override_language_method:
                language_token = context.language
                method_token = context.method
    else:
        output_path = build_run_file_path(
            language=language_token,
            method=method_token,
            timestamp=timestamp_token,
            filename=filename,
            root=root,
        ).resolve()
    ensure_directory(output_path.parent)
    return ResolvedRunOutputPath(
        path=output_path,
        language=language_token,
        method=method_token,
        timestamp=timestamp_token,
    )


def resolve_run_output_from_input(
    *,
    input_path: Path,
    filename: str,
    method_suffix: str,
    explicit_language: Optional[str] = None,
    explicit_method: Optional[str] = None,
    explicit_timestamp: Optional[str] = None,
    override: Optional[Path] = None,
    bare_method_stem: str = "",
    fallback_language: str = "",
    require_language_method: bool = True,
) -> ResolvedRunOutputPath:
    """Resolve output path using explicit args plus inference from an input file path."""
    input_context = parse_segmented_run_context(input_path)
    legacy_language, legacy_method = _infer_language_method_from_path(input_path)
    language_token = (
        str(explicit_language or "").strip().lower()
        or (input_context.language if input_context is not None else "")
        or legacy_language
        or str(fallback_language or "").strip().lower()
    )
    method_token = (
        str(explicit_method or "").strip().lower()
        or (input_context.method if input_context is not None else "")
        or legacy_method
        or _infer_method_prefix_from_filename(
            input_path,
            suffix=method_suffix,
            bare_stem=bare_method_stem,
        )
    )
    if require_language_method and (not language_token or not method_token):
        raise ValueError(
            "Cannot infer language/method for canonical output path. "
            "Pass --language and --method or use canonical "
            "data/segmented/<language>/<method>/<timestamp>/... paths."
        )

    return resolve_run_output_file(
        language=language_token,
        method=method_token,
        timestamp=str(explicit_timestamp or "").strip()
        or (input_context.timestamp if input_context is not None else ""),
        filename=filename,
        override=override,
        adopt_override_language_method=True,
    )


def write_run_metadata(
    run_dir: Path,
    *,
    language: str,
    method: str,
    timestamp: str,
    source_data_dir: Optional[Path] = None,
    source_file: Optional[Path] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write or merge compact run metadata in one segmented run directory."""
    now = datetime.now(timezone.utc).isoformat()
    out_path = run_dir.expanduser().resolve() / RUN_METADATA_FILENAME
    ensure_directory(out_path.parent)

    payload: dict[str, Any] = {}
    if out_path.exists():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except json.JSONDecodeError:
            payload = {}

    payload.setdefault("created_at_utc", now)
    payload["updated_at_utc"] = now
    payload["language"] = _normalize_text_token(language, label="language")
    payload["method"] = _normalize_text_token(method, label="method")
    payload["timestamp"] = _normalize_timestamp(timestamp)

    if source_data_dir is not None:
        payload["source_data_dir"] = str(source_data_dir.expanduser().resolve())

    if source_file is not None:
        source_path = source_file.expanduser().resolve()
        payload["latest_output_file"] = str(source_path)
        output_files = list(payload.get("output_files", []))
        output_name = source_path.name
        if output_name and output_name not in output_files:
            output_files.append(output_name)
        payload["output_files"] = output_files

    if extra:
        existing_extra = payload.get("extra")
        merged_extra: dict[str, Any] = (
            dict(existing_extra) if isinstance(existing_extra, dict) else {}
        )
        merged_extra.update(dict(extra))
        payload["extra"] = merged_extra

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
