"""Finnish noun rule tables for rule-based stem extraction."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import pandas as pd

from ..stem_models import (
    SuffixTable,
    StemModel,
    StemResult,
    SuffixStemModel,
    normalize_analysed,
    normalize_phon,
)


SUFFIXES: SuffixTable = {
    "NOUN": {
        "nom.sg": (
            "nen",
            "tɑ",
            "to",
            "deˣ",
            "ːeˣ",
            "ːɑ",
            "ːi",
            "ːo",
            "ːu",
            "si",
            "ki",
            "ti",
            "tu",
        ),
        "gen.sg": (
            "n",
            "in",
            "en",
            "den",
            "jen",
            "ksen",
            "sen",
            "men",
            "yn",
            "on",
            "un",
            "ːn",
            "ːen",
            "ːin",
            "ːon",
            "ːun",
        ),
        "part.sg": (
            "ɑ",
            "æ",
            "ɑː",
            "æː",
            "tɑ",
            "tæ",
            "tːɑ",
            "tːæ",
            "eɑ",
            "eæ",
            "iɑ",
            "iæ",
            "oɑ",
            "uɑ",
            "yæ",
            "ːiɑ",
            "ːiæ",
            "ːoɑ",
            "ːuɑ",
        ),
        "ill.sg": (
            "n",
            "ɑːn",
            "æːn",
            "iːn",
            "eːn",
            "oːn",
            "uːn",
            "yːn",
            "kseːn",
            "seːn",
            "teːn",
        ),
        "iness.sg": (
            "sːɑ",
            "sːæ",
            "isːɑ",
            "isːæ",
            "esːɑ",
            "esːæ",
            "ksːɑ",
            "ksːæ",
        ),
        "elat.sg": (
            "stɑ",
            "stæ",
            "istɑ",
            "istæ",
            "estɑ",
            "estæ",
            "kstɑ",
            "kstæ",
        ),
        "nom.pl": (
            "t",
            "et",
            "it",
            "ot",
            "ut",
            "yt",
            "set",
            "kset",
        ),
        "gen.pl": (
            "jen",
            "ien",
            "si͜en",
            "sti͜en",
            "ksi͜en",
            "den",
            "tten",
        ),
        "part.pl": (
            "jɑ",
            "jæ",
            "oja",
            "øjæ",
            "ejɑ",
            "ejæ",
            "e͜itɑ",
            "e͜itæ",
            "ksiɑ",
            "ksiæ",
        ),
        "ill.pl": (
            # Broad heuristics: analysed_phon_form validation is preferred when available.
            "hin",
            "ihin",
            "iːn",
            "siːn",
        ),
        "iness.pl": (
            "isːɑ",
            "isːæ",
            "esːɑ",
            "esːæ",
            "ksisːɑ",
            "ksisːæ",
            "sisːɑ",
            "sisːæ",
        ),
        "elat.pl": (
            "stɑ",
            "stæ",
            "istɑ",
            "istæ",
            "estɑ",
            "estæ",
            "kstɑ",
            "kstæ",
        ),
    }
}


def resolve_class(
    lexeme_id: str,
    lexeme_row: Optional[pd.Series],
    lexeme_forms: pd.DataFrame,
) -> str:
    _ = (lexeme_id, lexeme_row, lexeme_forms)
    return "NOUN"


class FinnishRuleBasedStemModel(StemModel):
    """Finnish-specific model with optional analysed-form validation."""

    def __init__(
        self,
        analysed_column: Optional[str],
        surface_column: str = "surface_value",
    ) -> None:
        self.analysed_column = analysed_column
        self.surface_column = surface_column

    def supported_slots(self) -> Iterable[str]:  # pragma: no cover - static data
        return SUFFIXES["NOUN"].keys()

    def extract(
        self,
        slot_label: str,
        lexeme_id: str,
        lexeme_row: Optional[pd.Series],
        form_row: pd.Series,
        lexeme_forms: pd.DataFrame,
    ) -> StemResult:
        _ = (lexeme_id, lexeme_row, lexeme_forms)
        surface = normalize_phon(form_row.get(self.surface_column))
        suffixes = SUFFIXES["NOUN"].get(slot_label, ())
        stem, suffix = SuffixStemModel._strip_suffix(surface, suffixes)
        if not stem:
            stem = surface

        validated = self._validated_analysis(form_row)
        if validated is not None:
            analysed_stem, analysed_suffix = validated
            if analysed_stem != stem or (analysed_suffix or "") != (suffix or ""):
                stem, suffix = analysed_stem, analysed_suffix
        return StemResult(stem=stem, exponent=suffix)

    def _validated_analysis(
        self,
        form_row: pd.Series,
    ) -> Optional[Tuple[str, Optional[str]]]:
        if not self.analysed_column:
            return None
        analysed = form_row.get(self.analysed_column)
        if not isinstance(analysed, str) or "+" not in analysed:
            return None
        left, right = analysed.rsplit("+", 1)
        stem = normalize_analysed(left)
        exponent = normalize_analysed(right) or None
        return stem, exponent
