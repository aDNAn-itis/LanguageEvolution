# coding=utf-8
# Copyright 2025 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Phonological definitions."""

# TODO(rws): We should merge this with what we are doing for ConLang.

import pynini as py

from difflib import SequenceMatcher
from pynini.lib import byte
from pynini.lib import rewrite


CONSONANT_LIST = [
  "p",
  "b",
  "t",
  "d",
  "k",
  "g",
  "f",
  "v",
  "θ",
  "ð",
  "x",
  "ɣ",
  "m",
  "n",
  "ŋ",
  "h",
  "j",
  "w",
  "l",
]

VOWEL_LIST = ["a", "e", "i", "o", "u", "ə", "ɨ", "ʉ", "y", "œ"]
FULL_VOWEL_LIST = ["a", "e", "i", "o", "u", "y", "œ"]
REDUCED_VOWEL_LIST = ["ə", "ɨ", "ʉ"]

VOWELS = py.union(*VOWEL_LIST)
FULL_VOWELS = py.union(*FULL_VOWEL_LIST)
REDUCED_VOWELS = py.union(*REDUCED_VOWEL_LIST)
CONSONANTS = py.union(*CONSONANT_LIST)

SIGMA = byte.BYTE

SIGMA_STAR = py.closure(SIGMA)

ACCENT_MARK = "'"

ACCENT = py.accep(ACCENT_MARK)

SECONDARY_ACCENT_MARK = '"'

SECONDARY_ACCENT = py.accep(SECONDARY_ACCENT_MARK)

ACCENTS = py.union(ACCENT, SECONDARY_ACCENT)

MORPH_BOUNDARY = "+"

WORD_BOUNDARY = "#"

# NB: This is not currently used.

def similarity(form1: str, form2: str) -> float:
  """Returns the distance between form1 and form2.

  This just computes string edit distance. In the future we want to substitute
  this with phonetic similarity using some sort of weighted Levenshtein
  """
  # ignore accent
  return SequenceMatcher(lambda c: c in "'\"", form1, form2).ratio()
