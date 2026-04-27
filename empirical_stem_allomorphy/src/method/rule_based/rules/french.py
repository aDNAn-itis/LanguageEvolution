"""French verb rule tables for rule-based stem extraction."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ..stem_models import SuffixTable

# The class-2 (-ir/-iss) augment is intentionally *not* stripped as part
# of the exponent. Class 2 shares the class-1/3 inflectional endings, so
# the -iss- augment (transcribed as -s- in Vlexique) stays in the stem
# and surfaces as the classical short-stem (fini-) vs long-stem (finis-)
# allomorphy of French conjugation 2.
_DEFAULT_PRS_ENDINGS: dict[str, tuple[str, ...]] = {
    "ind.prs.1.sg": (),
    "ind.prs.2.sg": (),
    "ind.prs.3.sg": (),
    "ind.prs.1.pl": ("ɔ̃",),
    "ind.prs.2.pl": ("e",),
    "ind.prs.3.pl": (),
    "sbjv.prs.1.sg": (),
    "sbjv.prs.2.sg": (),
    "sbjv.prs.3.sg": (),
    "sbjv.prs.1.pl": ("jɔ̃", "ɔ̃"),
    "sbjv.prs.2.pl": ("je", "e"),
    "sbjv.prs.3.pl": (),
}


SUFFIXES: SuffixTable = {
    "1": dict(_DEFAULT_PRS_ENDINGS),
    "2": dict(_DEFAULT_PRS_ENDINGS),
    "3": dict(_DEFAULT_PRS_ENDINGS),
}


def resolve_class(
    lexeme_id: str,
    lexeme_row: Optional[pd.Series],
    lexeme_forms: pd.DataFrame,
) -> str:
    label = ""
    lemma = ""
    if lexeme_row is not None:
        raw = lexeme_row.get("inflection_class")
        label = str(raw or "").strip().lower()
        lemma = str(
            lexeme_row.get("label")
            or lexeme_row.get("lexeme_id")
            or lexeme_row.get("lexeme")
            or ""
        ).strip().lower()
    if not lemma:
        lemma = str(lexeme_id or "").strip().lower()
    if not lemma and not lexeme_forms.empty:
        lemma = str(lexeme_forms.iloc[0].get("lexeme") or "").strip().lower()

    if label.startswith("1"):
        return "1"
    if label.startswith("2"):
        return "2"
    if label.startswith("3"):
        return "3"
    if lemma.endswith("ir"):
        return "2"
    if lemma.endswith(("re", "oir")):
        return "3"
    return "1"
