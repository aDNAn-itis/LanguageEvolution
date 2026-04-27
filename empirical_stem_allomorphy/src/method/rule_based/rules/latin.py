"""Latin verb rule tables for rule-based stem extraction."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ..stem_models import SuffixTable, normalize_phon


SUFFIXES: SuffixTable = {
    "1": {
        "prs.act.ind.1.sg": ("oː",),
        "prs.act.ind.2.sg": ("aːs",),
        "prs.act.ind.3.sg": ("at",),
        "prs.act.ind.1.pl": ("aːmus",),
        "prs.act.ind.2.pl": ("aːtis",),
        "prs.act.ind.3.pl": ("ant",),
        "prs.act.sbjv.1.sg": ("em",),
        "prs.act.sbjv.2.sg": ("eːs",),
        "prs.act.sbjv.3.sg": ("et",),
        "prs.act.sbjv.1.pl": ("eːmus",),
        "prs.act.sbjv.2.pl": ("eːtis",),
        "prs.act.sbjv.3.pl": ("ent",),
    },
    "2": {
        "prs.act.ind.1.sg": ("eoː",),
        "prs.act.ind.2.sg": ("eːs",),
        "prs.act.ind.3.sg": ("et",),
        "prs.act.ind.1.pl": ("eːmus",),
        "prs.act.ind.2.pl": ("eːtis",),
        "prs.act.ind.3.pl": ("ent",),
        "prs.act.sbjv.1.sg": ("eam",),
        "prs.act.sbjv.2.sg": ("eaːs",),
        "prs.act.sbjv.3.sg": ("eat",),
        "prs.act.sbjv.1.pl": ("eaːmus",),
        "prs.act.sbjv.2.pl": ("eaːtis",),
        "prs.act.sbjv.3.pl": ("eant",),
    },
    "3": {
        "prs.act.ind.1.sg": ("oː",),
        "prs.act.ind.2.sg": ("is",),
        "prs.act.ind.3.sg": ("it",),
        "prs.act.ind.1.pl": ("imus",),
        "prs.act.ind.2.pl": ("itis",),
        "prs.act.ind.3.pl": ("unt",),
        "prs.act.sbjv.1.sg": ("am",),
        "prs.act.sbjv.2.sg": ("aːs",),
        "prs.act.sbjv.3.sg": ("at",),
        "prs.act.sbjv.1.pl": ("aːmus",),
        "prs.act.sbjv.2.pl": ("aːtis",),
        "prs.act.sbjv.3.pl": ("ant",),
    },
    "3IO": {
        "prs.act.ind.1.sg": ("ioː",),
        "prs.act.ind.2.sg": ("is",),
        "prs.act.ind.3.sg": ("it",),
        "prs.act.ind.1.pl": ("imus",),
        "prs.act.ind.2.pl": ("itis",),
        "prs.act.ind.3.pl": ("iunt",),
        "prs.act.sbjv.1.sg": ("iam",),
        "prs.act.sbjv.2.sg": ("iaːs",),
        "prs.act.sbjv.3.sg": ("iat",),
        "prs.act.sbjv.1.pl": ("iaːmus",),
        "prs.act.sbjv.2.pl": ("iaːtis",),
        "prs.act.sbjv.3.pl": ("iant",),
    },
    "4": {
        "prs.act.ind.1.sg": ("ioː",),
        "prs.act.ind.2.sg": ("iːs",),
        "prs.act.ind.3.sg": ("it",),
        "prs.act.ind.1.pl": ("iːmus",),
        "prs.act.ind.2.pl": ("iːtis",),
        "prs.act.ind.3.pl": ("iunt",),
        "prs.act.sbjv.1.sg": ("iam",),
        "prs.act.sbjv.2.sg": ("iaːs",),
        "prs.act.sbjv.3.sg": ("iat",),
        "prs.act.sbjv.1.pl": ("iaːmus",),
        "prs.act.sbjv.2.pl": ("iaːtis",),
        "prs.act.sbjv.3.pl": ("iant",),
    },
}


def resolve_class(
    lexeme_id: str,
    lexeme_row: Optional[pd.Series],
    lexeme_forms: pd.DataFrame,
) -> str:
    # Auto-staging typically restricts the dataset to the selected analysis slots,
    # so we cannot rely on infinitive cells being present. Infer conjugation from
    # present indicative surface forms instead.
    def _plain(text: object) -> str:
        return normalize_phon(str(text or "")).replace("ˈ", "").replace("'", "")

    def _surface(cell: str) -> str:
        row = lexeme_forms[lexeme_forms["cell"] == cell].head(1)
        if row.empty:
            return ""
        return _plain(row.iloc[0].get("surface_value"))

    prs_2sg = _surface("prs.act.ind.2.sg")
    prs_1sg = _surface("prs.act.ind.1.sg")

    if prs_2sg.endswith("iːs"):
        return "4"
    if prs_2sg.endswith("eːs"):
        return "2"
    if prs_2sg.endswith("aːs"):
        return "1"
    if prs_2sg.endswith("is"):
        return "3IO" if prs_1sg.endswith("ioː") else "3"

    if prs_1sg.endswith("eoː"):
        return "2"
    if prs_1sg.endswith("ioː"):
        return "4"
    return "1"
