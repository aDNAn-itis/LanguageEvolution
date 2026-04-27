"""Hungarian noun rule tables for rule-based stem extraction."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

from ..stem_models import SuffixTable


def _variants(prefix: str, vowels: Sequence[str], suffix: str = "") -> Tuple[str, ...]:
    return tuple(f"{prefix}{v}{suffix}" for v in vowels)


def _consonant_variants(consonants: Sequence[str], endings: Sequence[str]) -> Tuple[str, ...]:
    return tuple(f"{consonant}{ending}" for consonant in consonants for ending in endings)


def _prefix_variants(prefixes: Sequence[str], endings: Sequence[str]) -> Tuple[str, ...]:
    return tuple(f"{prefix}{ending}" for prefix in prefixes for ending in endings)


BACK_VOWELS: Tuple[str, ...] = ("a", "ɒ", "o", "u", "aː", "ɒː", "oː", "uː")
FRONT_VOWELS: Tuple[str, ...] = (
    "e",
    "ɛ",
    "i",
    "y",
    "ø",
    "œ",
    "eː",
    "ɛː",
    "iː",
    "yː",
    "øː",
    "œː",
)
ALL_VOWELS: Tuple[str, ...] = BACK_VOWELS + FRONT_VOWELS
CONSONANTS: Tuple[str, ...] = (
    "b",
    "c",
    "d",
    "f",
    "ɡ",
    "ɟ",
    "h",
    "j",
    "k",
    "l",
    "m",
    "n",
    "ɲ",
    "p",
    "r",
    "s",
    "ʃ",
    "t",
    "v",
    "z",
    "ʒ",
    "ʦ",
    "ʧ",
    "ʣ",
    "ʤ",
)

DAT_SUFFIXES = _variants("n", ALL_VOWELS, "k")
INESSIVE_SUFFIXES = _variants("b", ALL_VOWELS, "n")
INSTRUMENTAL_SUFFIXES = _variants("v", ALL_VOWELS, "l") + _consonant_variants(
    CONSONANTS,
    ("ɒl", "ɛl"),
)
TRANSLATIVE_SUFFIXES = ("vaː", "veː", "vɛː", "vøː", "viː") + _consonant_variants(
    CONSONANTS,
    ("aː", "eː"),
)

# Plural oblique cells surface as <linking-vowel?> + plural -k- + case suffix
# (e.g. gráf-ok-nak, gráf-ok-ban, gráf-ok-kal with kk-gemination). We need to
# strip the plural formative together with the case suffix, otherwise the -k-
# (and any linking vowel) is absorbed into the stem and manufactures spurious
# sg↔pl stem allomorphy. PLURAL_PREFIXES covers both vowel-final stems (bare -k-)
# and consonant-final stems with every plausible linking vowel.
PLURAL_LINKING_VOWELS: Tuple[str, ...] = ("", "o", "ɒ", "e", "ɛ", "ø", "œ")
PLURAL_PREFIXES: Tuple[str, ...] = tuple(f"{v}k" for v in PLURAL_LINKING_VOWELS)


NOUN_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "nom.sg": (),
    "acc.sg": ("t",) + _variants("", ALL_VOWELS, "t"),
    "dat.sg": DAT_SUFFIXES,
    "inst.sg": INSTRUMENTAL_SUFFIXES,
    "trans.sg": TRANSLATIVE_SUFFIXES,
    "in_ess.sg": INESSIVE_SUFFIXES,
    "nom.pl": ("k",) + _variants("", ALL_VOWELS, "k"),
    "acc.pl": _prefix_variants(PLURAL_PREFIXES, ("ɒt", "ɛt")),
    "dat.pl": _prefix_variants(PLURAL_PREFIXES, ("nɒk", "nɛk")),
    # inst.pl and trans.pl geminate the plural -k- with the case-initial v-
    # (gráf-ok-kal, gráf-ok-ká), so the stripped exponent starts with -kk-.
    "inst.pl": _prefix_variants(PLURAL_PREFIXES, ("kɒl", "kɛl")),
    "trans.pl": _prefix_variants(PLURAL_PREFIXES, ("kaː", "keː")),
    "in_ess.pl": _prefix_variants(PLURAL_PREFIXES, ("bɒn", "bɛn")),
}


SUFFIXES: SuffixTable = {"NOUN": NOUN_SUFFIXES}


def resolve_class(
    lexeme_id: str,
    lexeme_row: Optional[pd.Series],
    lexeme_forms: pd.DataFrame,
) -> str:
    _ = (lexeme_id, lexeme_row, lexeme_forms)
    return "NOUN"
