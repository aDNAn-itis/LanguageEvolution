"""Library of common phonological rules."""

import core.phonology.phonemes as phonemes

import pynini as py

from core.phonology.phonrules import Rule


def delete(expr: py.FstLike) -> py.FstLike:
    return py.cross(expr, "")


def d(expr: py.FstLike) -> py.FstLike:
    return delete(expr)


def insert(expr: py.FstLike) -> py.FstLike:
    return py.cross("", expr)


def i(expr: py.FstLike) -> py.FstLike:
    return insert(expr)


def a(expr: py.FstLike) -> py.FstLike:
    return py.accep(expr)


def t(expr1: py.FstLike, expr2: py.FstLike) -> py.FstLike:
    return py.cross(expr1, expr2)


def u(*args: list[py.FstLike]) -> py.FstLike:
  return py.union(*args)


def I(expr: py.FstLike) -> py.FstLike:
  return py.invert(expr)


_SIGMA = phonemes.SIGMA
_SIGMA_STAR = phonemes.SIGMA_STAR

_VOWELS = phonemes.VOWELS
_FRONT_VOWELS = py.union("e", "i", "y", "œ")
_BACK_VOWELS = _VOWELS - _FRONT_VOWELS
_FULL_VOWELS = phonemes.FULL_VOWELS
_REDUCED_VOWELS = phonemes.REDUCED_VOWELS
_CONSONANTS = phonemes.CONSONANTS

_REDUCE = py.string_map(
    [
        ("a", "ə"),
        ("e", "ɨ"),
        ("i", "ɨ"),
        ("o", "ə"),
        ("u", "ʉ"),
        ("y", "ɨ"),
        ("œ", "ə"),
    ]
)

_FULL_REDUCE = py.string_map(
    [
        ("a", "ə"),
        ("e", "ə"),
        ("i", "ə"),
        ("o", "ə"),
        ("u", "ə"),
        ("y", "ə"),
        ("œ", "ə"),
    ]
)

_ACCENT_MARK = a(phonemes.ACCENT_MARK)

_SECONDARY_ACCENT_MARK = a(phonemes.SECONDARY_ACCENT_MARK)

MORPH_BOUNDARY = phonemes.MORPH_BOUNDARY
GAP_MARKER = phonemes.GAP_MARKER
_MORPH = py.union(a(MORPH_BOUNDARY), GAP_MARKER).optimize()

_CSTAR = py.closure(_CONSONANTS)

_ACCQ = _ACCENT_MARK.ques

_MORPHQ = _MORPH.ques

_UNVOICED = py.union("p", "t", "k", "f", "θ", "x")

_DEVOICING = py.string_map(
    [
        ("b", "p"),
        ("d", "t"),
        ("g", "k"),
        ("z", "s"),
        ("v", "f"),
        ("ð", "θ"),
        ("ɣ", "x"),
    ]
)

_VOICING = py.invert(_DEVOICING)

_NASAL = py.union("m", "n", "ŋ")

_NASAL_ASSIMILATION = (
    t(_NASAL, "m") + _MORPHQ + py.union("p", "b", "f", "v", "m")
    | t(_NASAL, "n") + _MORPHQ + py.union("t", "d", "θ", "ð", "n")
    | t(_NASAL, "ŋ") + _MORPHQ + py.union("k", "g", "x", "ɣ", "ŋ")
)

_NON_ACCENT = _SIGMA - (_ACCENT_MARK | _SECONDARY_ACCENT_MARK)

_FRONT = "i"

_FRONTING = py.union(
    t("a", "e"),
    t("o", "œ"),
    t("u", "y"),
)

################################################################################
# Rule definitions
################################################################################

ACCENT_SHIFT = Rule(
    delete(_ACCENT_MARK),
    "",
    _SIGMA_STAR + _ACCENT_MARK,
    _SIGMA_STAR,
    "AccentShift",
)

# Secondary accent before main accent

DEACCENT = Rule(
    t(_ACCENT_MARK, _SECONDARY_ACCENT_MARK),
    "",
    _SIGMA_STAR + _ACCENT_MARK,
    _SIGMA_STAR,
    "Deaccent",
)

IAMBIC_REVERSAL = Rule(
    insert('"')
    + _VOWELS
    + _CSTAR
    + delete('"')
    + _VOWELS
    + (_CONSONANTS | _MORPH).closure(),
    "",
    "'",
    _SIGMA_STAR,
    "IambicReversal",
)

REDUCE_VOWEL = Rule(
    _REDUCE,
    _FULL_VOWELS + _CSTAR + (_VOWELS + _CSTAR).closure(),
    (_CSTAR + _VOWELS).closure() + (_CONSONANTS | _MORPH).closure() + _ACCENT_MARK,
    _SIGMA_STAR,
    "ReduceVowel",
)

FULL_REDUCE_VOWEL = Rule(
    _FULL_REDUCE,
    _FULL_VOWELS + _CSTAR + (_VOWELS + _CSTAR).closure(),
    (_CSTAR + _VOWELS).closure() + (_CONSONANTS | _MORPH).closure() + _ACCENT_MARK,
    _SIGMA_STAR,
    "FullReduceVowel",
)

REDUCE_VOWEL_AFTER_NON_ACCENT = Rule(
    _REDUCE,
    _NON_ACCENT | "[BOS]",
    "",
    _SIGMA_STAR,
    "ReduceVowelAfterNonAccent",
)

FULL_REDUCE_VOWEL_AFTER_NON_ACCENT = Rule(
    _FULL_REDUCE,
    _NON_ACCENT | "[BOS]",
    "",
    _SIGMA_STAR,
    "FullReduceVowelAfterNonAccent",
)

DEL_SCHWA = Rule(delete(_REDUCED_VOWELS), "", "", _SIGMA_STAR, "DelSchwa")

VOICING_ASSIMILATION = Rule(
    _DEVOICING,
    "",
    (_MORPH | _ACCENT_MARK).closure() + _UNVOICED,
    _SIGMA_STAR,
    "VoicingAssimilation",
    direction="rtl",
)

INTERVOCALIC_VOICING = Rule(
    _VOICING,
    _VOWELS + (_MORPH | _ACCENT_MARK).closure(),
    (_MORPH | _ACCENT_MARK).closure() + _VOWELS,
    _SIGMA_STAR,
    "IntervocalicVoicing",
    direction="rtl",
)

FINAL_DEVOICING = Rule(
    _DEVOICING,
    "",
    py.closure(_MORPH) + "[EOS]",
    _SIGMA_STAR,
    "FinalDevoicing",
    direction="rtl",
)

NASAL_ASSIMILATION = Rule(
    _NASAL_ASSIMILATION,
    "",
    "",
    _SIGMA_STAR,
    "NasalAssimilation",
    direction="rtl",
)

FRONTING = Rule(
    _FRONTING,
    "",
    (_CONSONANTS | _MORPH | _ACCENT_MARK).closure() + _FRONT,
    _SIGMA_STAR,
    "Fronting",
    direction="rtl",
)

APOCOPE = Rule(
    delete(_REDUCED_VOWELS),
    "",
    "[EOS]",
    _SIGMA_STAR,
    "Apocope",
)

# Rule similar to the Italian j -> g before back vowels
FORTITION = Rule(
    t("j", "g"),
    py.union("l", "n") + _MORPH.ques,
    (_MORPH | _ACCENT_MARK).closure() + _BACK_VOWELS,
    _SIGMA_STAR,
    "Fortition",
)

# Simple vowel assimilation across morph boundary
_MA = _MORPH + _ACCENT_MARK.ques

VOWEL_ASSIMILATION = Rule(
    py.union(
        a("a") + _MA + t(_VOWELS, "a"),
        a("e") + _MA + t(_VOWELS, "e"),
        a("i") + _MA + t(_VOWELS, "i"),
        a("o") + _MA + t(_VOWELS, "o"),
        a("u") + _MA + t(_VOWELS, "u"),
    ),
    "",
    "",
    _SIGMA_STAR,
    "VowelAssimilation",
)

# Latin-like vowel assimilation:
#
# a + o  -> -o
# a + a  -> -a
# a + u  -> -a
# e + o  -> -eo
# e + e  -> -e
# e + a  -> -e
# e + u  -> -eu
# i + o  -> -io
# i + a  -> -i
# i + e  -> -i
# i + o  -> -iu

LATIN_VOWEL_ASSIMILATION = Rule(
    py.union(
        a("a") + _MA + t("o", "o"),
        a("a") + _MA + t("u", "a"),
        a("a") + _MA + t("e", "a"),
        a("e") + _MA + t("o", "eo"),
        a("e") + _MA + t("a", "e"),
        a("e") + _MA + t("u", "eu"),
        a("i") + _MA + t("o", "io"),
        a("i") + _MA + t("a", "i"),
        a("i") + _MA + t("e", "i"),
        a("i") + _MA + t("u", "iu"),
    ),
    "",
    "",
    _SIGMA_STAR,
    "LatinVowelAssimilation",
)

# Vowel deletion prior to morph boundary
VOWEL_DELETION = Rule(
    delete(_VOWELS),
    "",
    _MA + _VOWELS,
    _SIGMA_STAR,
    "VowelDeletion",
)


DEL_MORPH = Rule(delete(_MORPH), "", "", _SIGMA_STAR, "DelMorph")

# Bundles of rules that make sense together

CONSERVATIVE_1 = [
    DEACCENT,
    IAMBIC_REVERSAL,
    REDUCE_VOWEL,
    NASAL_ASSIMILATION,
    VOICING_ASSIMILATION,
]
CONSERVATIVE_2 = [
    DEACCENT,
    IAMBIC_REVERSAL,
    REDUCE_VOWEL_AFTER_NON_ACCENT,
    NASAL_ASSIMILATION,
    VOICING_ASSIMILATION,
]
RADICAL_1 = [
    DEACCENT,
    IAMBIC_REVERSAL,
    REDUCE_VOWEL,
    DEL_SCHWA,
    NASAL_ASSIMILATION,
    VOICING_ASSIMILATION,
]
RADICAL_2 = [
    DEACCENT,
    IAMBIC_REVERSAL,
    REDUCE_VOWEL_AFTER_NON_ACCENT,
    DEL_SCHWA,
    NASAL_ASSIMILATION,
    VOICING_ASSIMILATION,
]
FRONTING_APOCOPE_FORTITION = [
    DEACCENT,
    IAMBIC_REVERSAL,
    NASAL_ASSIMILATION,
    VOICING_ASSIMILATION,
    FORTITION,
    FRONTING,
    REDUCE_VOWEL_AFTER_NON_ACCENT,
    APOCOPE,
]
