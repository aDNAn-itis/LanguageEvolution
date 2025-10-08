"""Compute stem alternation signatures from IPA-only paradigms.

Reads long-format paradigms and outputs, per lexeme, the ordered IPA stems
and their integer signature encoding (left-to-right, new stem → next integer).
"""
from __future__ import annotations

import argparse
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .common import configure_logging, load_json_file, read_table, write_table
from .datasets import SLOTSETS, SlotSpec, make_slotset


# Approximate IPA endings mirroring the orthographic set.
DEFAULT_IPA_EXPONENTS = {
    "ARE": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("a",),
        "IND.PRS.1PL": ("jamo", "amo"),   # parl-iamo ~ manɟʒ-amo (“mangiamo”)
        "IND.PRS.2PL": ("ate",),
        "IND.PRS.3PL": ("ano",),

        "SBJV.PRS.1SG": ("i",),
        "SBJV.PRS.2SG": ("i",),
        "SBJV.PRS.3SG": ("i",),
        "SBJV.PRS.1PL": ("jamo", "amo"),
        "SBJV.PRS.2PL": ("jate", "ate"),  # parliate ~ mangiate
        "SBJV.PRS.3PL": ("ino",),
    },

    "ERE": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("e",),
        "IND.PRS.1PL": ("jamo", "amo"),
        "IND.PRS.2PL": ("ete",),
        "IND.PRS.3PL": ("ono",),

        "SBJV.PRS.1SG": ("a",),
        "SBJV.PRS.2SG": ("a",),
        "SBJV.PRS.3SG": ("a",),
        "SBJV.PRS.1PL": ("jamo", "amo"),
        "SBJV.PRS.2PL": ("jate", "ate"),  # prendiate ~ leg(g)iate→[ledˈdʒa.te]
        "SBJV.PRS.3PL": ("ano",),
    },

    "IRE": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("e",),
        "IND.PRS.1PL": ("jamo", "amo"),
        "IND.PRS.2PL": ("ite",),
        "IND.PRS.3PL": ("ono",),

        "SBJV.PRS.1SG": ("a",),
        "SBJV.PRS.2SG": ("a",),
        "SBJV.PRS.3SG": ("a",),
        "SBJV.PRS.1PL": ("jamo", "amo"),
        "SBJV.PRS.2PL": ("jate", "ate"),  # partiate ~ mang(i)ate-type stems
        "SBJV.PRS.3PL": ("ano",),
    },

    # -IRE with -isc-: same suffixes; the -isc- is a stem allomorph (1/2/3SG, 3PL IND; 1/2/3SG, 3PL SBJV)
    "IRE_ISC": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("e",),
        "IND.PRS.1PL": ("jamo", "amo"),
        "IND.PRS.2PL": ("ite",),
        "IND.PRS.3PL": ("ono",),

        "SBJV.PRS.1SG": ("a",),
        "SBJV.PRS.2SG": ("a",),
        "SBJV.PRS.3SG": ("a",),
        "SBJV.PRS.1PL": ("jamo", "amo"),
        "SBJV.PRS.2PL": ("jate", "ate"),
        "SBJV.PRS.3PL": ("ano",),
    },
}

DEFAULT_ORTH_EXPONENTS = {
    "ARE": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("a",),
        "IND.PRS.1PL": ("iamo", "amo"),
        "IND.PRS.2PL": ("ate",),
        "IND.PRS.3PL": ("ano",),

        "SBJV.PRS.1SG": ("i",),
        "SBJV.PRS.2SG": ("i",),
        "SBJV.PRS.3SG": ("i",),
        "SBJV.PRS.1PL": ("iamo", "amo"),
        "SBJV.PRS.2PL": ("iate", "ate"),
        "SBJV.PRS.3PL": ("ino",),
    },

    "ERE": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("e",),
        "IND.PRS.1PL": ("iamo", "amo"),
        "IND.PRS.2PL": ("ete",),
        "IND.PRS.3PL": ("ono",),

        "SBJV.PRS.1SG": ("a",),
        "SBJV.PRS.2SG": ("a",),
        "SBJV.PRS.3SG": ("a",),
        "SBJV.PRS.1PL": ("iamo", "amo"),
        "SBJV.PRS.2PL": ("iate", "ate"),
        "SBJV.PRS.3PL": ("ano",),
    },

    "IRE": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("e",),
        "IND.PRS.1PL": ("iamo", "amo"),
        "IND.PRS.2PL": ("ite",),
        "IND.PRS.3PL": ("ono",),

        "SBJV.PRS.1SG": ("a",),
        "SBJV.PRS.2SG": ("a",),
        "SBJV.PRS.3SG": ("a",),
        "SBJV.PRS.1PL": ("iamo", "amo"),
        "SBJV.PRS.2PL": ("iate", "ate"),
        "SBJV.PRS.3PL": ("ano",),
    },

    "IRE_ISC": {
        "IND.PRS.1SG": ("o",),
        "IND.PRS.2SG": ("i",),
        "IND.PRS.3SG": ("e",),
        "IND.PRS.1PL": ("iamo", "amo"),
        "IND.PRS.2PL": ("ite",),
        "IND.PRS.3PL": ("ono",),

        "SBJV.PRS.1SG": ("a",),
        "SBJV.PRS.2SG": ("a",),
        "SBJV.PRS.3SG": ("a",),
        "SBJV.PRS.1PL": ("iamo", "amo"),
        "SBJV.PRS.2PL": ("iate", "ate"),
        "SBJV.PRS.3PL": ("ano",),
    },
}


@dataclass
class StemResult:
    stem_ipa: str
    removed_ipa: Optional[str]


class StemExtractor:
    """Strip exponents (endings) from IPA forms only."""

    def __init__(
        self,
        slotset: Tuple[SlotSpec, ...],
        exponents: Optional[Mapping[str, Mapping[str, Iterable[str]]]] = None,
    ) -> None:
        self.slotset = slotset
        self.exponents = exponents or DEFAULT_IPA_EXPONENTS

    def normalise_conjugation(
        self,
        conjugation_hint: Optional[str],
        lemma: Optional[str],
        forms: Optional[Sequence[str]] = None,
        ipa_forms: Optional[Sequence[str]] = None,
    ) -> str:
        if conjugation_hint is not None and not (isinstance(conjugation_hint, float) and math.isnan(conjugation_hint)):
            conj_norm = str(conjugation_hint).strip().upper()
            conj_norm = conj_norm.replace("-", "_")
            if "ARE" in conj_norm:
                return "ARE"
            if "IRE" in conj_norm and "ISC" in conj_norm:
                return "IRE_ISC"
            if "IRE" in conj_norm:
                return "IRE"
            if "ERE" in conj_norm:
                return "ERE"
        joined_forms = " ".join(f or "" for f in (forms or ())).lower()
        if joined_forms and re.search(r"isc[aeio]", joined_forms):
            return "IRE_ISC"
        joined_ipa = " ".join(f or "" for f in (ipa_forms or ())).lower()
        if joined_ipa and re.search(r"i(?:ʃ|sk)[aeio]", joined_ipa):
            return "IRE_ISC"
        if lemma:
            lemma_lower = lemma.lower().strip()
            if lemma_lower.endswith("are"):
                return "ARE"
            if lemma_lower.endswith("ere"):
                return "ERE"
            if lemma_lower.endswith("ire"):
                return "IRE"
        # Default fallback when nothing else is available.
        return "ARE"

    @staticmethod
    def _normalize_ipa(form: str) -> str:
        # Collapse internal whitespace to ensure WikiPron tokenized IPA matches suffixes
        return "".join((form or "").split())

    @staticmethod
    def _strip_suffix(form: str, suffixes: Iterable[str]) -> Tuple[str, Optional[str]]:
        form = StemExtractor._normalize_ipa(form)
        for suffix in sorted(suffixes, key=len, reverse=True):
            if not suffix:
                continue
            start = StemExtractor._suffix_start(form, suffix)
            if start is not None:
                return form[:start], form[start:]
        return form, None

    @staticmethod
    def _suffix_start(form: str, suffix: str) -> Optional[int]:
        plain_form = form.replace("ˈ", "")
        plain_suffix = suffix.replace("ˈ", "")
        if not plain_form.endswith(plain_suffix):
            return None
        i = len(form) - 1
        j = len(plain_suffix) - 1
        while j >= 0 and i >= 0:
            char = form[i]
            if char == "ˈ":
                i -= 1
                continue
            if char != plain_suffix[j]:
                return None
            i -= 1
            j -= 1
        if j >= 0:
            return None
        while i >= 0 and form[i] == "ˈ":
            i -= 1
        return i + 1

    def extract(
        self,
        slot_label: str,
        conjugation: str,
        ipa_form: Optional[str],
        orth_form: Optional[str],
    ) -> StemResult:
        ipa_form = ipa_form or ""
        orth_form = orth_form or ""

        ipa_suffixes = self.exponents.get(conjugation, {}).get(slot_label, ())
        ipa_stem, ipa_removed = self._strip_suffix(ipa_form, ipa_suffixes)
        return StemResult(stem_ipa=ipa_stem or ipa_form, removed_ipa=ipa_removed)


def load_paradigms(path: Path) -> pd.DataFrame:
    try:
        return read_table(path)
    except pd.errors.EmptyDataError:
        # Return an empty table with expected schema so downstream code can proceed
        return pd.DataFrame(
            columns=[
                "lexeme_id",
                "lemma",
                "slot_label",
                "slot_index",
                "orth_form",
                "ipa",
                "conjugation",
                "source",
            ]
        )


def encode_signature(stems: Sequence[str]) -> List[int]:
    mapping: Dict[str, int] = {}
    signature: List[int] = []
    next_id = 0
    for stem in stems:
        key = stem if stem is not None else ""
        if key not in mapping:
            mapping[key] = next_id
            next_id += 1
        signature.append(mapping[key])
    return signature


def _strip_stress_marks(text: str) -> str:
    return text.replace("ˈ", "").replace("'", "")


def compute_signatures(
    paradigms: pd.DataFrame,
    slotset: Tuple[SlotSpec, ...],
    exponents: Optional[Mapping[str, Mapping[str, Iterable[str]]]] = None,
    representation: str = "ipa",
    surface_column: Optional[str] = None,
    strip_stress: bool = False,
) -> pd.DataFrame:
    if representation not in {"ipa", "orth"}:
        raise ValueError("representation must be 'ipa' or 'orth'")

    surface_column = surface_column or ("ipa" if representation == "ipa" else "orth_form")
    required_columns = {"lexeme_id", "lemma", "slot_index", "slot_label", "orth_form", surface_column}
    missing = required_columns.difference(paradigms.columns)
    if missing:
        raise ValueError(f"Paradigms table missing required columns: {sorted(missing)}")

    default_exponents = DEFAULT_IPA_EXPONENTS if representation == "ipa" else DEFAULT_ORTH_EXPONENTS
    extractor = StemExtractor(slotset, exponents=exponents or default_exponents)
    ordered_slots = {spec.label: idx for idx, spec in enumerate(slotset)}

    forms_key = "forms_ipa" if representation == "ipa" else "forms_orth"
    stems_key = "stems_ipa" if representation == "ipa" else "stems_orth"
    removed_key = "removed_suffixes_ipa" if representation == "ipa" else "removed_suffixes_orth"

    records: List[Dict[str, object]] = []
    for lexeme_id, group in paradigms.groupby("lexeme_id"):
        group_sorted = group.sort_values("slot_index")
        orth_forms_all = [str(x) if pd.notna(x) else "" for x in group_sorted["orth_form"].tolist()]
        surface_forms_all = [str(x) if pd.notna(x) else "" for x in group_sorted[surface_column].tolist()]
        conj_hint = group_sorted.iloc[0].get("conjugation")
        lemma = group_sorted.iloc[0]["lemma"]
        conjugation = extractor.normalise_conjugation(conj_hint, lemma, orth_forms_all, surface_forms_all)

        stems: List[str] = []
        removed_suffixes: List[Optional[str]] = []
        forms: List[str] = []
        slot_labels: List[str] = []

        for _, row in group_sorted.iterrows():
            slot_label = str(row["slot_label"])
            if slot_label not in ordered_slots:
                continue
            surface_raw = row.get(surface_column)
            orth_raw = row.get("orth_form")
            surface_value = "" if pd.isna(surface_raw) else str(surface_raw)
            orth_value = "" if pd.isna(orth_raw) else str(orth_raw)
            result = extractor.extract(slot_label, conjugation, surface_value, orth_value)
            stem_value = result.stem_ipa
            removed_value = result.removed_ipa
            if strip_stress and representation == "ipa":
                stem_value = _strip_stress_marks(stem_value)
                if removed_value is not None:
                    removed_value = _strip_stress_marks(removed_value)
                surface_value = _strip_stress_marks(surface_value)
            stems.append(stem_value)
            removed_suffixes.append(removed_value)
            forms.append(surface_value)
            slot_labels.append(slot_label)

        if len(stems) != len(slotset):
            logging.warning(
                "Skipping lexeme %s (expected %d slots, found %d)",
                lexeme_id,
                len(slotset),
                len(stems),
            )
            continue

        signature = encode_signature(stems)
        record: Dict[str, object] = {
            "lexeme_id": lexeme_id,
            "lemma": group_sorted.iloc[0]["lemma"],
            "conjugation": conjugation,
            "lemma_freq": group_sorted.iloc[0].get("lemma_freq"),
            "signature": signature,
            forms_key: forms,
            stems_key: stems,
            removed_key: removed_suffixes,
            "slots": slot_labels,
            "representation": representation,
            "stress_stripped": bool(strip_stress and representation == "ipa"),
        }
        records.append(record)

    return pd.DataFrame(records)


def _load_exponents(path: Optional[Path]) -> Optional[Mapping[str, Mapping[str, Iterable[str]]]]:
    data = load_json_file(path)
    return data


def write_output(df: pd.DataFrame, out_path: Path) -> None:
    # Ensure headers exist even when no lemmas were extracted
    if df.empty:
        df = pd.DataFrame(
            columns=[
                "lexeme_id",
                "lemma",
                "conjugation",
                "lemma_freq",
                "signature",
                "stems_ipa",
                "forms_ipa",
                "slots",
                "removed_suffixes_ipa",
                "representation",
                "stems_orth",
                "forms_orth",
                "removed_suffixes_orth",
                "stress_stripped",
            ]
        )
    else:
        expected_columns = [
            "lexeme_id",
            "lemma",
            "conjugation",
            "lemma_freq",
            "signature",
            "stems_ipa",
            "forms_ipa",
            "slots",
            "removed_suffixes_ipa",
            "representation",
            "stems_orth",
            "forms_orth",
            "removed_suffixes_orth",
            "stress_stripped",
        ]
        list_like = {"stems_ipa", "forms_ipa", "removed_suffixes_ipa", "stems_orth", "forms_orth", "removed_suffixes_orth", "slots"}
        for col in expected_columns:
            if col not in df.columns:
                if col in list_like:
                    df[col] = [[] for _ in range(len(df))]
                else:
                    df[col] = pd.NA
        df = df[expected_columns]
    write_table(df, out_path)


def _configure_logging(verbose: bool) -> None:
    configure_logging(verbose)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compute stem alternation signatures from paradigms.")
    parser.add_argument("--in", dest="input_path", required=True, type=Path, help="Input paradigms file")
    parser.add_argument("--out", dest="output_path", required=True, type=Path, help="Output path")
    parser.add_argument("--slotset", default="present12", choices=sorted(SLOTSETS.keys()))
    parser.add_argument("--moods", nargs="*", default=None)
    parser.add_argument("--tenses", nargs="*", default=None)
    parser.add_argument("--persons", nargs="*", default=None)
    parser.add_argument("--numbers", nargs="*", default=None)
    parser.add_argument(
        "--ipa-exponents",
        type=Path,
        default=None,
        help="Optional JSON overriding ending sets (defaults depend on representation)",
    )
    parser.add_argument("--orthographic", action="store_true", help="Use orthographic surface forms instead of IPA")
    parser.add_argument(
        "--surface-column",
        type=str,
        default=None,
        help="Column to use for stem extraction (defaults to 'ipa' or 'orth_form' depending on representation)",
    )
    parser.add_argument(
        "--strip-stress",
        action="store_true",
        help="Remove primary stress markers from IPA stems before computing signatures",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)
    if args.moods and args.tenses and args.persons and args.numbers:
        slotset = make_slotset(args.moods, args.tenses, args.persons, args.numbers)
    else:
        slotset = SLOTSETS[args.slotset]
    paradigms = load_paradigms(args.input_path)

    logging.info("Computing signatures for %d lemma×slot rows", len(paradigms))
    exponents_override = _load_exponents(args.ipa_exponents)
    representation = "orth" if args.orthographic else "ipa"
    signatures = compute_signatures(
        paradigms,
        slotset,
        exponents=exponents_override,
        representation=representation,
        surface_column=args.surface_column,
        strip_stress=args.strip_stress,
    )
    logging.info(
        "Extracted signatures for %d lemmas (representation=%s)",
        len(signatures),
        representation,
    )

    write_output(signatures, args.output_path)
    logging.info("Wrote signatures to %s", args.output_path)


if __name__ == "__main__":  # pragma: no cover
    main()
