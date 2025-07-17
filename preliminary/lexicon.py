# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Language utilities."""
import collections
import phonrules
import random
import synonyms
import utils

import numpy as np
import phonemes as ph
import pynini as py
import rule_library as rules

from absl import logging
from typing import Dict, Optional, Sequence, Tuple


def _rem_accent(form):
  return form.replace('"', "").replace("'", "")


class Lexicon:
  """Container for lexicon."""
  def __init__(
      self,
      template: py.FstLike,
      other_templates: Sequence[py.FstLike]=[],
      length_balance: bool=False,
  ) -> None:
    self._template = template
    self._other_templates = other_templates
    self._forms = list(self._template.paths().ostrings())
    for template in self._other_templates:
      self._forms.extend(list(template.paths().ostrings()))
    if length_balance:
      stats = collections.defaultdict(int)
      for f in self._forms:
        stats[len(f)] += 1
      max_cnt = max(stats.values())
      new_forms = []
      for f in self._forms:
        for _ in range(max_cnt // stats[len(f)]):
          new_forms.append(f)
      self._forms = new_forms
    random.shuffle(self._forms)

  @property
  def forms(self) -> Sequence[str]:
    return self._forms

  def random(self, n: int=100, reshuffle: bool=True) -> Sequence[str]:
    if reshuffle:
      random.shuffle(self._forms)
    return self._forms[:n]


SYNONYM_IMAGE_WIDTH_TO_HEIGHT_RATIO = 10


def gen_relative_frequencies(
    affix_list: Sequence[str],
    sorted: bool=False
) -> Sequence[float]:
  """Generates relative frequencies for affixes.

  Args:
    affix_list: A list of affixes.
  Returns:
    A list of normalized probabilities.
  """
  result = []
  for _ in range(len(affix_list)):
    result.append(random.random())
  tot = sum(result)
  if sorted:
    result.sort(reverse=True)
  return [f/tot for f in result]


#
TEMPLATES = {}


def template(spec: py.FstLike, name: str):
  """Create a named template and store in TEMPLATES.
  """
  TEMPLATES[name] = spec
  return spec


# Some template definitions

VC = template(
  ph.FULL_VOWELS +
  ph.CONSONANTS.ques,
  "VC",
)

CVC = template(
  ph.CONSONANTS.ques +
  ph.FULL_VOWELS +
  ph.CONSONANTS.ques,
  "CVC",
)

CVCCVC = template(
  (ph.CONSONANTS +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   ph.CONSONANTS.ques +
   ph.FULL_VOWELS +
   ph.CONSONANTS.ques
   ) | CVC,
  "CVCCVC",
)

CVCVC = template(
  (ph.CONSONANTS +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   ph.FULL_VOWELS +
   ph.CONSONANTS.ques
   ) | CVC,
  "CVCVC",
)


# Some stressed template definitions

S_V = template(
  py.accep("'").ques +
  ph.FULL_VOWELS,
  "S_V",
)

S_VC = template(
  py.accep("'").ques +
  ph.FULL_VOWELS +
  ph.CONSONANTS.ques,
  "S_VC",
)

S_CVC = template(
  ph.CONSONANTS.ques +
  py.accep("'").ques +
  ph.FULL_VOWELS +
  ph.CONSONANTS.ques,
  "S_CVC",
)

S_CVCCVC = template(
  (ph.CONSONANTS +
   "'" +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   ph.CONSONANTS.ques +
   ph.FULL_VOWELS +
   ph.CONSONANTS.ques
   ) | (
     ph.CONSONANTS.ques +
     py.accep("'") +
     ph.FULL_VOWELS +
     ph.CONSONANTS.ques
   ),
  "S_CVCCVC",
)

S_CVCVC = template(
  (ph.CONSONANTS +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   "'" +
   ph.FULL_VOWELS +
   ph.CONSONANTS.ques
   ) | (
     ph.CONSONANTS.ques +
     py.accep("'") +
     ph.FULL_VOWELS +
     ph.CONSONANTS.ques
   ),
  "S_CVCVC",
)

S_CVCVCj = template(
  (ph.CONSONANTS +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   "'" +
   ph.FULL_VOWELS +
   ph.CONSONANTS.ques +
   py.accep("j").ques
   ) | (
     ph.CONSONANTS.ques +
     py.accep("'") +
     ph.FULL_VOWELS +
     ph.CONSONANTS.ques +
     py.accep("j").ques
   ),
  "S_CVCVCj",
)

S_CVCCVCj = template(
  (ph.CONSONANTS +
   "'" +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   ph.CONSONANTS.ques +
   ph.FULL_VOWELS +
   ph.CONSONANTS.ques +
   py.accep("j").ques
   ) | (
     ph.CONSONANTS.ques +
     py.accep("'") +
     ph.FULL_VOWELS +
     ph.CONSONANTS.ques +
     py.accep("j").ques
   ),
  "S_CVCCVCj",
)

S_CVCCV = template(
  (ph.CONSONANTS +
   "'" +
   ph.FULL_VOWELS +
   ph.CONSONANTS +
   ph.CONSONANTS.ques +
   ph.FULL_VOWELS
   ) | (
     ph.CONSONANTS.ques +
     py.accep("'") +
     ph.FULL_VOWELS
   ),
  "S_CVCCV",
)
