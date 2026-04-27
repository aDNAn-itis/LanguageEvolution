#!/usr/bin/env python3
"""Sample lexeme examples for a predicted stem-alternation signature."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

from analysis import sample_signature_examples, signature_distribution
from dataset_io.output import SEGMENTED_FORMS_FILENAME, STEM_LEXEMES_FILENAME
from dataset_io.segmented import read_csv_rows
from paradigms import default_profile_for_language, resolve_cells
from signatures import build_signature_tables
from utils import ensure_directory, parse_signature, positive_int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample random lexeme examples with a given stem signature",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Segmented run directory, segmented_forms.csv, or stem_lexemes.csv",
    )
    parser.add_argument(
        "--signature",
        default=None,
        help='Canonical signature to sample, for example "0-1-1-0"',
    )
    parser.add_argument(
        "--rank",
        type=positive_int,
        default=None,
        help="Sample the signature at this distribution rank instead of naming it",
    )
    parser.add_argument(
        "--top-signatures",
        type=positive_int,
        default=None,
        help="Sample examples for each of the top K signatures",
    )
    parser.add_argument(
        "--all-signatures",
        action="store_true",
        help="Sample examples for every observed signature",
    )
    parser.add_argument(
        "--random-signature",
        action="store_true",
        help="Choose one observed signature uniformly at random",
    )
    parser.add_argument(
        "--n",
        type=positive_int,
        default=10,
        help="Maximum number of lexemes to sample",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible examples",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language token used to choose the default profile when --profile is omitted",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Profile id used to rebuild signatures from segmented forms",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Keep lexemes missing profile cells when rebuilding signatures",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional CSV path for sampled examples",
    )
    return parser


def _canonical_signature(value: object) -> str:
    return "-".join(str(part) for part in parse_signature(value))


def _compact_form_summary(
    rows: Sequence[Mapping[str, object]],
    *,
    cell_order: Optional[Sequence[str]],
) -> dict[str, str]:
    order = {cell: idx for idx, cell in enumerate(cell_order or [])}
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        lexeme = str(row.get("lexeme", "")).strip()
        if lexeme:
            grouped.setdefault(lexeme, []).append(row)

    summaries: dict[str, str] = {}
    for lexeme, lexeme_rows in grouped.items():
        ordered = sorted(
            lexeme_rows,
            key=lambda row: (
                order.get(str(row.get("cell", "")).strip(), len(order)),
                str(row.get("cell", "")).strip(),
            ),
        )
        parts = []
        for row in ordered:
            cell = str(row.get("cell", "")).strip()
            surface = str(row.get("surface_form", "")).strip()
            stem = str(row.get("stem", "")).strip()
            suffix = str(row.get("suffix", "")).strip()
            segmented = f"{stem}+{suffix}" if suffix else stem
            parts.append(f"{cell}:{surface}={segmented}")
        summaries[lexeme] = " | ".join(parts)
    return summaries


def _profile_cells(language: Optional[str], profile: Optional[str]) -> tuple[str, Optional[list[str]]]:
    profile_id = (profile or "").strip()
    if not profile_id and language:
        profile_id = default_profile_for_language(language.strip().lower())
    if not profile_id:
        return "", None
    return profile_id, resolve_cells(profile_id)


def _load_examples_input(
    path: Path,
    *,
    cell_order: Optional[Sequence[str]],
    require_complete_paradigm: bool,
) -> tuple[pd.DataFrame, Path]:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        forms_path = resolved / SEGMENTED_FORMS_FILENAME
        if forms_path.exists():
            return _load_segmented_forms(
                forms_path,
                cell_order=cell_order,
                require_complete_paradigm=require_complete_paradigm,
            )
        signature_path = resolved / STEM_LEXEMES_FILENAME
        if not signature_path.exists():
            raise FileNotFoundError(
                f"No {SEGMENTED_FORMS_FILENAME} or {STEM_LEXEMES_FILENAME} found under {resolved}"
            )
        return pd.read_csv(signature_path), signature_path

    if not resolved.exists():
        raise FileNotFoundError(f"Input not found: {resolved}")
    header = set(pd.read_csv(resolved, nrows=0).columns)
    if resolved.name == SEGMENTED_FORMS_FILENAME or {"lexeme", "cell", "stem"} <= header:
        return _load_segmented_forms(
            resolved,
            cell_order=cell_order,
            require_complete_paradigm=require_complete_paradigm,
        )
    return pd.read_csv(resolved), resolved


def _load_segmented_forms(
    forms_path: Path,
    *,
    cell_order: Optional[Sequence[str]],
    require_complete_paradigm: bool,
) -> tuple[pd.DataFrame, Path]:
    rows = read_csv_rows(forms_path)
    lexeme_rows, _ = build_signature_tables(
        rows,
        cell_order=cell_order,
        require_complete_paradigm=require_complete_paradigm,
    )
    table = pd.DataFrame(lexeme_rows)
    summaries = _compact_form_summary(rows, cell_order=cell_order)
    if not table.empty:
        table["forms"] = table["lexeme"].map(summaries).fillna("")
    return table, forms_path


def _select_signatures(table: pd.DataFrame, args: argparse.Namespace) -> list[str]:
    selectors = [
        bool(args.signature),
        args.rank is not None,
        args.top_signatures is not None,
        bool(args.all_signatures),
        bool(args.random_signature),
    ]
    if sum(selectors) > 1:
        raise ValueError(
            "Choose only one of --signature, --rank, --top-signatures, "
            "--all-signatures, or --random-signature"
        )
    if "signature" not in table.columns:
        raise KeyError("Missing signature column")

    signatures = [
        parsed for parsed in (_canonical_signature(value) for value in table["signature"]) if parsed
    ]
    dist = signature_distribution(parse_signature(value) for value in signatures)
    if dist.empty:
        return []

    if args.signature:
        signature = _canonical_signature(args.signature)
        if not signature:
            raise ValueError(f"Invalid signature: {args.signature!r}")
        return [signature]
    if args.rank is not None:
        if args.rank > len(dist):
            raise ValueError(
                f"--rank {args.rank} is out of range; only {len(dist)} signatures are present"
            )
        return [str(dist.iloc[args.rank - 1]["signature"])]
    if args.top_signatures is not None:
        return [str(value) for value in dist.head(args.top_signatures)["signature"].tolist()]
    if args.all_signatures:
        return [str(value) for value in dist["signature"].tolist()]
    if args.random_signature:
        return [str(dist.sample(n=1, random_state=args.seed).iloc[0]["signature"])]
    return [str(dist.iloc[0]["signature"])]


def _examples_for_signatures(
    table: pd.DataFrame,
    *,
    signatures: Sequence[str],
    n: int,
    seed: Optional[int],
) -> pd.DataFrame:
    samples = []
    for idx, signature in enumerate(signatures):
        random_state = None if seed is None else seed + idx
        sample = sample_signature_examples(
            table,
            signature=signature,
            n=n,
            random_state=random_state,
        )
        if not sample.empty:
            sample.insert(0, "selected_signature", signature)
            samples.append(sample)
    if not samples:
        return pd.DataFrame()
    return pd.concat(samples, ignore_index=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    profile_id, cell_order = _profile_cells(args.language, args.profile)
    table, source = _load_examples_input(
        args.input,
        cell_order=cell_order,
        require_complete_paradigm=not args.allow_incomplete,
    )
    selected_signatures = _select_signatures(table, args)
    examples = _examples_for_signatures(
        table,
        signatures=selected_signatures,
        n=args.n,
        seed=args.seed,
    )

    print(f"Source: {source}")
    if profile_id:
        print(f"Profile: {profile_id}")
    print(f"Selected signatures: {', '.join(selected_signatures) if selected_signatures else '(none)'}")
    print(
        "Matched examples: "
        f"{len(examples)} of requested max {args.n} per selected signature"
    )

    if args.output_csv is not None:
        output = args.output_csv.expanduser().resolve()
        ensure_directory(output.parent)
        examples.to_csv(output, index=False)
        print(f"Examples written: {output}")
    elif not examples.empty:
        print(examples.to_csv(index=False).rstrip())


if __name__ == "__main__":  # pragma: no cover
    main()
