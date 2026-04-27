from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd


SuffixTable = Mapping[str, Mapping[str, Sequence[str]]]


@dataclass
class StemResult:
    stem: str
    exponent: Optional[str]
    # False when a non-empty suffix table was configured for the slot but no
    # entry matched the surface form. Callers can use this to drop lexemes
    # with unanalysable slots, matching the LLM pipeline's drop-on-failure
    # semantics. Cells whose suffix table is empty (legitimate bare stems,
    # e.g. French ind.prs.1.sg) stay ok=True.
    ok: bool = True


class StemModel:
    """Abstract base class for language-specific stem analysers."""

    def supported_slots(self) -> Iterable[str]:  # pragma: no cover - interface only
        return []

    def include_lexeme(self, lexeme_forms: pd.DataFrame) -> bool:
        """If False, the lexeme is omitted from the segmentation table."""
        return True

    def extract(
        self,
        slot_label: str,
        lexeme_id: str,
        lexeme_row: Optional[pd.Series],
        form_row: pd.Series,
        lexeme_forms: pd.DataFrame,
    ) -> StemResult:
        raise NotImplementedError


def normalize_phon(text: Optional[str]) -> str:
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    return "".join(str(text).split())


def normalize_analysed(text: Optional[str]) -> str:
    """Normalize analysed segment strings to match surface phon forms.

    Many Paralex analysed forms include inline markers (e.g. `#`, `ˣ`, `+`) that
    are not present in `phon_form`. We strip these markers while preserving
    segment content so that `stem + suffix` reconstructs the surface form.
    """

    value = normalize_phon(text)
    if not value:
        return ""
    return value.replace("#", "").replace("ˣ", "").replace("+", "")


class SegmentedStemModel(StemModel):
    """Use analysed phonological forms of the shape ``stem + exponent``.

    In some datasets (e.g. Estonian Paralex) the ``+`` delimiter marks both
    compound boundaries *and* inflectional stem–suffix boundaries.  To
    distinguish the two, we compute the minimum ``+`` count across all
    analysed forms for the lexeme — that minimum equals the number of
    compound boundaries.  Any form whose ``+`` count exceeds the minimum
    has an inflectional suffix after the rightmost ``+``; forms at the
    minimum are bare stems with no inflectional suffix.
    """

    def __init__(
        self,
        analysed_column: str,
        reference_slot: Optional[str] = None,
        *,
        exclude_compounded: bool = False,
    ) -> None:
        self.analysed_column = analysed_column
        self.reference_slot = reference_slot
        # When True, drop lexemes where Paralex `+` marks a compound in every
        # cell (min `+` count > 0). Simplex stems may still use `+` only
        # for inflectional stem–suffix splits in some cells.
        self.exclude_compounded = exclude_compounded

    def include_lexeme(self, lexeme_forms: pd.DataFrame) -> bool:
        if not self.exclude_compounded:
            return True
        return self._compound_boundary_count(lexeme_forms) == 0

    def supported_slots(self) -> Iterable[str]:  # pragma: no cover - segmentation-driven
        # No slot filtering: segmentation is provided for every cell.
        return []

    def extract(
        self,
        slot_label: str,
        lexeme_id: str,
        lexeme_row: Optional[pd.Series],
        form_row: pd.Series,
        lexeme_forms: pd.DataFrame,
    ) -> StemResult:
        analysed = form_row.get(self.analysed_column)
        if not analysed or "+" not in str(analysed):
            return self._fallback_stem(form_row, lexeme_forms)
        raw = str(analysed)
        n_plus = raw.count("+")
        compound_count = self._compound_boundary_count(lexeme_forms)
        if n_plus <= compound_count:
            # All + markers are compound boundaries — no inflectional suffix.
            stem = normalize_analysed(raw)
            return StemResult(stem=stem, exponent=None)
        left, right = raw.rsplit("+", 1)
        stem = normalize_analysed(left)
        exponent = normalize_analysed(right)
        return StemResult(stem=stem, exponent=exponent)

    def _compound_boundary_count(self, lexeme_forms: pd.DataFrame) -> int:
        """Minimum ``+`` count across analysed forms for the lexeme."""
        col = self.analysed_column
        if col not in lexeme_forms.columns:
            return 0
        min_count: Optional[int] = None
        for val in lexeme_forms[col]:
            if not isinstance(val, str) or not val.strip():
                continue
            count = val.count("+")
            if min_count is None or count < min_count:
                min_count = count
        return min_count or 0

    def _fallback_stem(
        self,
        form_row: pd.Series,
        lexeme_forms: Optional[pd.DataFrame],
    ) -> StemResult:
        surface = normalize_phon(form_row.get("surface_value"))
        if not surface:
            return StemResult(stem=surface, exponent=None)
        reference = self._reference_surface(lexeme_forms)
        if reference:
            prefix = self._longest_common_prefix(surface, reference)
            if prefix:
                remainder = surface[len(prefix) :]
                return StemResult(stem=prefix, exponent=remainder or None)
        return StemResult(stem=surface, exponent=None)

    def _reference_surface(self, lexeme_forms: Optional[pd.DataFrame]) -> Optional[str]:
        if not self.reference_slot or lexeme_forms is None:
            return None
        matches = lexeme_forms[lexeme_forms["cell"] == self.reference_slot]
        if matches.empty:
            matches = lexeme_forms.head(1)
        if matches.empty:
            return None
        return normalize_phon(matches.iloc[0].get("surface_value"))

    @staticmethod
    def _longest_common_prefix(a: str, b: str) -> str:
        end = 0
        max_len = min(len(a), len(b))
        while end < max_len and a[end] == b[end]:
            end += 1
        return a[:end]


class SuffixStemModel(StemModel):
    """Strip slot-specific suffixes from phonological forms."""

    def __init__(
        self,
        exponents: Mapping[str, Mapping[str, Sequence[str]]],
        class_resolver: Callable[[str, Optional[pd.Series], pd.DataFrame], str],
        surface_column: str = "surface_value",
    ) -> None:
        self.exponents = exponents
        self.class_resolver = class_resolver
        self.surface_column = surface_column

    def supported_slots(self) -> Iterable[str]:
        slots = set()
        for mapping in self.exponents.values():
            slots.update(mapping.keys())
        return slots

    def extract(
        self,
        slot_label: str,
        lexeme_id: str,
        lexeme_row: Optional[pd.Series],
        form_row: pd.Series,
        lexeme_forms: pd.DataFrame,
    ) -> StemResult:
        conjugation = self.class_resolver(lexeme_id, lexeme_row, lexeme_forms)
        suffixes = tuple(
            self.exponents.get(conjugation, {}).get(slot_label, ())
        )
        surface = normalize_phon(form_row.get(self.surface_column))
        stem, suffix = self._strip_suffix(surface, suffixes)
        if not stem:
            stem = surface
            suffix = None
        has_nonempty_candidates = any(s for s in suffixes)
        ok = not (has_nonempty_candidates and suffix is None)
        return StemResult(stem=stem, exponent=suffix, ok=ok)

    @staticmethod
    def _strip_suffix(form: str, suffixes: Iterable[str]) -> Tuple[str, Optional[str]]:
        for suffix in sorted(suffixes, key=len, reverse=True):
            if not suffix:
                continue
            start = SuffixStemModel._suffix_start(form, suffix)
            if start is not None:
                return form[:start], form[start:]
        return form, None

    @staticmethod
    def _suffix_start(form: str, suffix: str) -> Optional[int]:
        # Ignore stress markers when comparing while preserving them in the output
        plain_form = form.replace("ˈ", "").replace("'", "")
        plain_suffix = suffix.replace("ˈ", "").replace("'", "")
        if not plain_form.endswith(plain_suffix):
            return None
        i = len(form) - 1
        j = len(plain_suffix) - 1
        while j >= 0 and i >= 0:
            char = form[i]
            if char in {"ˈ", "'"}:
                i -= 1
                continue
            if char != plain_suffix[j]:
                return None
            i -= 1
            j -= 1
        if j >= 0:
            return None
        while i >= 0 and form[i] in {"ˈ", "'"}:
            i -= 1
        return i + 1
