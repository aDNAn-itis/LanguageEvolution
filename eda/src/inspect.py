"""Inspect a single lemma: show forms (IPA) and computed signature.

Usage:
  python -m src.inspect --lemma ABITUARE --dataset leffi \
    --leffi-root ./data/LeFFI --slotset present12

  python -m src.inspect --lemma abituare --dataset unimorph \
    --unimorph-path ./data/unimorph/ita.txt \
    --wikipron-path ./data/wikipron/ita_latn_broad.tsv \
    --slotset present12
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .datasets import (
    SLOTSETS,
    build_leffi_paradigms,
    build_unimorph_paradigms,
    make_slotset,
)
from .signatures import compute_signatures
from .common import configure_logging


def _build_slotset(args: argparse.Namespace):
    if args.moods and args.tenses and args.persons and args.numbers:
        return make_slotset(args.moods, args.tenses, args.persons, args.numbers)
    return SLOTSETS[args.slotset]


def _filter_lemma(df: pd.DataFrame, lemma: str) -> pd.DataFrame:
    lemma_norm = lemma.strip().lower()
    df_local = df.copy()
    df_local["lemma_norm"] = df_local["lemma"].astype(str).str.strip().str.lower()
    return df_local[df_local["lemma_norm"] == lemma_norm].drop(columns=["lemma_norm"])  # type: ignore[arg-type]


def _print_paradigm(df: pd.DataFrame) -> None:
    for _, row in df.sort_values("slot_index").iterrows():
        slot = row["slot_label"]
        orth = row.get("orth_form", None)
        ipa = row.get("ipa", None)
        print(f"{slot}\torth={orth}\tipa={ipa}")


def _print_signature(sig_df: pd.DataFrame) -> None:
    if sig_df.empty:
        print("No signature (lemma missing or incomplete)")
        return
    rec = sig_df.iloc[0]
    sig = rec["signature"]
    representation = rec.get("representation", "ipa")
    stems_key = "stems_orth" if representation == "orth" else "stems_ipa"
    suffix_key = "removed_suffixes_orth" if representation == "orth" else "removed_suffixes_ipa"
    stems = rec.get(stems_key, [])
    removed = rec.get(suffix_key, [])
    print(f"signature={sig} ({representation})")
    print(f"{stems_key}:")
    for idx, (slot, stem) in enumerate(zip(rec["slots"], stems)):
        suffix = removed[idx] if idx < len(removed) else None
        suffix_note = f" +[{suffix}]" if suffix else ""
        print(f"  {slot}\t{stem}{suffix_note}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect a lemma across builders and signatures")
    parser.add_argument("--lemma", required=True)
    parser.add_argument("--dataset", required=True, choices=("leffi", "unimorph"))
    parser.add_argument("--slotset", default="present12", choices=sorted(SLOTSETS.keys()))
    parser.add_argument("--moods", nargs="*", default=None)
    parser.add_argument("--tenses", nargs="*", default=None)
    parser.add_argument("--persons", nargs="*", default=None)
    parser.add_argument("--numbers", nargs="*", default=None)
    parser.add_argument("--leffi-root", default="data/LeFFI")
    parser.add_argument("--unimorph-path", default="data/unimorph/ita.txt")
    parser.add_argument("--wikipron-path", default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--orthographic", action="store_true", help="Use orthographic forms only")
    parser.add_argument("--strip-stress", action="store_true", help="Strip stress markers when computing signatures (IPA)")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)
    slotset = _build_slotset(args)

    if args.dataset == "leffi":
        paradigms = build_leffi_paradigms(Path(args.leffi_root), slotset)
    else:
        paradigms = build_unimorph_paradigms(
            Path(args.unimorph_path),
            slotset,
            Path(args.wikipron_path) if (args.wikipron_path and not args.orthographic) else None,
            use_ipa=not args.orthographic,
        )

    lemma_rows = _filter_lemma(paradigms, args.lemma)
    print("PARADIGM (lemma rows):")
    _print_paradigm(lemma_rows)

    if lemma_rows.empty:
        return
    representation = "orth" if args.orthographic else "ipa"
    sig_df = compute_signatures(
        lemma_rows,
        slotset,
        representation=representation,
        strip_stress=args.strip_stress,
    )
    print("\nSIGNATURE:")
    _print_signature(sig_df)


if __name__ == "__main__":
    main()
