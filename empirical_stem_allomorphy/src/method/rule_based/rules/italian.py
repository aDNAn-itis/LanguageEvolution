"""Italian verb rule tables for rule-based stem extraction."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ..stem_models import SuffixTable


# The inchoative augment -isc-/-iʃʃ- of finire-type verbs is intentionally
# *not* stripped as part of the exponent: ISC verbs share the plain IRE
# endings, so the augment stays in the stem and surfaces as a stem alternant
# (fin- vs fin'isk-/fin'iʃʃ-) alongside the stress-conditioned rizotonico/
# arrizotonico split that SuffixStemModel already produces for free.
SUFFIXES: SuffixTable = {
    "ARE": {
        "prs.ind.1.sg": ("o",),
        "prs.ind.2.sg": ("i",),
        "prs.ind.3.sg": ("a",),
        "prs.ind.1.pl": ("jamo", "amo"),
        "prs.ind.2.pl": ("ate",),
        "prs.ind.3.pl": ("ano",),
        "prs.sbjv.1.sg": ("i",),
        "prs.sbjv.2.sg": ("i",),
        "prs.sbjv.3.sg": ("i",),
        "prs.sbjv.1.pl": ("jamo", "amo"),
        "prs.sbjv.2.pl": ("jate", "ate"),
        "prs.sbjv.3.pl": ("ino",),
    },
    "ERE": {
        "prs.ind.1.sg": ("o",),
        "prs.ind.2.sg": ("i",),
        "prs.ind.3.sg": ("e",),
        "prs.ind.1.pl": ("jamo", "amo"),
        "prs.ind.2.pl": ("ete",),
        "prs.ind.3.pl": ("ono",),
        "prs.sbjv.1.sg": ("a",),
        "prs.sbjv.2.sg": ("a",),
        "prs.sbjv.3.sg": ("a",),
        "prs.sbjv.1.pl": ("jamo", "amo"),
        "prs.sbjv.2.pl": ("jate", "ate"),
        "prs.sbjv.3.pl": ("ano",),
    },
    "IRE": {
        "prs.ind.1.sg": ("o",),
        "prs.ind.2.sg": ("i",),
        "prs.ind.3.sg": ("e",),
        "prs.ind.1.pl": ("jamo", "amo"),
        "prs.ind.2.pl": ("ite",),
        "prs.ind.3.pl": ("ono",),
        "prs.sbjv.1.sg": ("a",),
        "prs.sbjv.2.sg": ("a",),
        "prs.sbjv.3.sg": ("a",),
        "prs.sbjv.1.pl": ("jamo", "amo"),
        "prs.sbjv.2.pl": ("jate", "ate"),
        "prs.sbjv.3.pl": ("ano",),
    },
}


def resolve_class(
    lexeme_id: str,
    lexeme_row: Optional[pd.Series],
    lexeme_forms: pd.DataFrame,
) -> str:
    lemma = (
        lexeme_row["lexeme_id"]
        if lexeme_row is not None and "lexeme_id" in lexeme_row
        else lexeme_id
    )
    lemma = str(lemma or "").strip().lower()
    if lemma.endswith("are"):
        return "ARE"
    if lemma.endswith("ire"):
        return "IRE"
    if lemma.endswith("ere"):
        return "ERE"
    if lemma.endswith(("arre", "orre", "urre")):
        return "ERE"
    return "ARE"
