"""Top-level method selector for empirical stem allomorphy pipelines."""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

from paradigms import default_profile_for_language
from paths import RAW_DATA_ROOT


@dataclass(frozen=True)
class CommandTarget:
    module: str
    entrypoint: str
    help: str


METHOD_TARGETS: Dict[str, CommandTarget] = {
    "rule-based": CommandTarget(
        module="method.rule_based.cli",
        entrypoint="main",
        help="Run the rule-based segmentation export pipeline",
    ),
    "llm": CommandTarget(
        module="method.llm.cli",
        entrypoint="main",
        help="Run LLM segmentation pipeline",
    ),
    "signatures": CommandTarget(
        module="commands.signatures",
        entrypoint="main",
        help="Run shared signature construction from normalized segmented datasets",
    ),
    "signature-analysis": CommandTarget(
        module="commands.signature_analysis",
        entrypoint="main",
        help="Run shared signature statistics and plotting",
    ),
    "signature-examples": CommandTarget(
        module="commands.signature_examples",
        entrypoint="main",
        help="Sample lexemes with a selected predicted stem signature",
    ),
    "signature-comparison": CommandTarget(
        module="commands.signature_comparison",
        entrypoint="main",
        help="Compare signature tables across segmented runs",
    ),
    "segmentation-comparison": CommandTarget(
        module="commands.segmentation_comparison",
        entrypoint="main",
        help="Compare segmented form rows across segmented runs",
    ),
    "segmentation-examples": CommandTarget(
        module="commands.segmentation_examples",
        entrypoint="main",
        help="Build default signature and segmentation review example datasets",
    ),
    "distribution-shape": CommandTarget(
        module="commands.distribution_shape",
        entrypoint="main",
        help="Fit power law shape summaries to signature distributions",
    ),
    "staging": CommandTarget(
        module="commands.staging",
        entrypoint="main",
        help="Create filtered Paralex-compatible staging datasets under data/staging",
    ),
}

LANGUAGE_ARG_METHODS = frozenset(
    {
        "rule-based",
        "signatures",
        "signature-analysis",
        "signature-examples",
        "segmentation-comparison",
        "segmentation-examples",
        "staging",
    }
)


def _load_handler(target: CommandTarget) -> Callable[[Optional[Sequence[str]]], None]:
    module = importlib.import_module(target.module)
    return getattr(module, target.entrypoint)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Empirical stem allomorphy unified CLI")
    parser.add_argument(
        "--method",
        required=True,
        choices=tuple(METHOD_TARGETS),
        help="Method family to run",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=(
            "Optional shared language token. Forwarded to method CLIs that accept --language, "
            "or mapped to a default --profile for profile-driven methods."
        ),
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected method entrypoint",
    )
    return parser


def _normalize_forwarded_args(raw: Sequence[str]) -> list[str]:
    forwarded = list(raw)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return forwarded


def _has_flag(argv: Sequence[str], flag: str) -> bool:
    return any(part == flag or part.startswith(f"{flag}=") for part in argv)


def _inject_language_context(
    *,
    method: str,
    language: Optional[str],
    forwarded: Sequence[str],
) -> list[str]:
    updated = list(forwarded)
    token = (language or "").strip().lower()
    if not token:
        return updated

    def _resolve_profile(language_token: str) -> str:
        try:
            return default_profile_for_language(language_token)
        except KeyError as exc:
            message = exc.args[0] if exc.args else str(exc)
            raise SystemExit(message) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    if method in LANGUAGE_ARG_METHODS:
        if not _has_flag(updated, "--language"):
            updated = ["--language", token, *updated]
        return updated

    if method == "llm":
        if not _has_flag(updated, "--profile"):
            profile_id = _resolve_profile(token)
            updated = ["--profile", profile_id, *updated]
        if not _has_flag(updated, "--data-dir"):
            updated = ["--data-dir", str((RAW_DATA_ROOT / token).resolve()), *updated]
        return updated

    return updated


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    parsed = parser.parse_args(argv)
    method = parsed.method
    language = parsed.language
    forwarded = _normalize_forwarded_args(parsed.args)

    target = METHOD_TARGETS[method]
    forwarded = _inject_language_context(
        method=method,
        language=language,
        forwarded=forwarded,
    )

    try:
        handler = _load_handler(target)
    except ModuleNotFoundError as exc:
        missing = exc.name or "dependency"
        raise SystemExit(
            f"Failed to load method '{method}' because '{missing}' is not installed."
        ) from exc
    handler(forwarded)


if __name__ == "__main__":
    main()
