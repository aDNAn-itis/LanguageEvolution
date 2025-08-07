"""Basic definitions of paradigms along with entropic measures.

Sources:

Milizia, Paolo. 2013. "L’equilibrio nella codifica morfologica". Rome: Carocci
editore.

Milizia, Paolo. 2015. "Patterns of syncretism and paradigm complexity."  In
Matthew Baerman, Dunstan Brown and Greville Corbett (eds.) "Understanding and
Measuring Morphological Complexity." Pp. 167-184. Oxford: Oxford University
Press.

"""
# NB The following should not be needed if we have __init__.py so I need to
# figure out why having these does not work.
import os
import sys
sys.path.append(os.path.abspath("."))

import collections
import math
import numpy as np

from copy import deepcopy
from phonology.phonemes import MORPH_BOUNDARY, WORD_BOUNDARY
from typing import Any, Dict, Sequence, Tuple


class Feature:
  def __init__(
      self,
      name: str,
      values: Sequence[str],
      relative_frequencies: Sequence[float]=[],
  ):
    if relative_frequencies:
      assert len(relative_frequencies) == len(values)
      probabilities = (
        np.array(relative_frequencies) / sum(relative_frequencies)
      ).tolist()
      self.probabilities = {v: p for v, p in zip(values, probabilities)}
    else:
      self.probabilities = {}
    self.name = name
    self.values = values

  @property
  def featvals(self) -> Sequence[str]:
    return [f"{self.name}={v}" for v in self.values]

  def probability(self, featval) -> float:
    val = featval.split("=")[-1]
    return self.probabilities[val] if val in self.probabilities else 0.


class Paradigm:
  def __init__(self, features: Sequence[Feature]):
    self.features = features
    self.feature_values = []
    self.build_slots()
    self._domain = self.slot_probs

  def build_slots(self) -> None:

    def enumerate_slots(features):
      if not features:
        yield "", 1.0
      else:
        for featvals, cum_prob in enumerate_slots(features[1:]):
          for featval in features[0].featvals:
            prob = features[0].probability(featval)
            combo = f"{featval},{featvals}" if featvals else f"{featval}"
            yield combo, prob * cum_prob

    self.slot_probs = {}
    for slot, prob in enumerate_slots(self.features):
      self.feature_values.append(slot)
      self.slot_probs[slot] = prob

  def compute_entropy(self) -> Tuple[float]:
    h = -sum([math.log(p, 2) * p for p in self._domain.values()])
    log_n = math.log(len(self._domain), 2)
    d = log_n - h
    try:
      r = 1 - h / log_n
    except ZeroDivisionError:
      r = 0.
    return h, d, r

  def compute_ambiguity(self) -> Tuple[float]:
    """Returns a measure of ambiguity based on negative entropy.

    In this case we assign equal probability to each slot since the point is to
    assign the lowest cost to a system that has the minimum ambiguity

      one function <=> one form

    and that cost should be sensitive only to the number of distinctions to be
    made, not on their relative likelihood of occurrence. But this has one
    disadvantage: a system with one and only one form will have the maximum
    negative entropy of 0 no matter how many meanings are to be
    distinguished. This seems a bit counterintuitive, so we also return another
    measure, namely the maximum probability associated with any of the forms.
    """
    n = len(self.slot_probs)
    try:
      sem = self.affix_form_semantics
    except AttributeError:
      sem = None
    if sem:
      sem = self.affix_form_semantics
      ps = [len(sem[f])/n for f in sem]
    else:
      ps = [1/n for _ in range(n)]
    h = sum([math.log(p, 2) * p for p in ps])
    return h, max(ps)


class ParadigmInstance(Paradigm):
  """Affixes."""
  def __init__(self, features: Sequence[Feature], affix_type="suffix"):
    assert affix_type in ["suffix", "prefix", "circumfix", "infix"]
    super(ParadigmInstance, self).__init__(features)
    self.affix_forms = collections.defaultdict(str)
    self.affix_form_probs = collections.defaultdict(float)
    self.affix_form_semantics = collections.defaultdict(list)
    self.affix_type = affix_type  # More on this later.
    ## Note that we currently allow just one form per paradigm for a given slot.
    self.semantics_to_inflection = collections.defaultdict(str)

  def set_affix_form(self, slot: str, form: str) -> None:
    self._domain = self.affix_form_probs
    assert slot in self.slot_probs
    if slot in self.affix_forms:
      oldform = self.affix_forms[slot]
      self.affix_form_probs[oldform] -= self.slot_probs[slot]
      self.affix_form_semantics[oldform].remove(slot)
      if not self.affix_form_semantics[oldform]:
        del self.affix_form_semantics[oldform]
        del self.affix_form_probs[oldform]
    self.affix_forms[slot] = form
    self.affix_form_probs[form] += self.slot_probs[slot]
    self.affix_form_semantics[form].append(slot)
    self.semantics_to_inflection[slot] = form

  def _signature(self, domain: Dict[str, str]) -> Sequence[int]:
    sig = []
    values = {}
    idx = 0
    for slot in self.feature_values:
      form = domain[slot]
      if form not in values:
        values[form] = idx
        idx += 1
      sig.append(values[form])
    return sig

  def affix_signature(self) -> Sequence[int]:
    return self._signature(self.affix_forms)

  def replace_all(self, form1: str, form2: str) -> None:
    slots = self.affix_form_semantics[form1][::]
    for slot in slots:
      self.set_affix_form(slot, form2)

  @property
  def num_affixes(self) -> int:
    return len(self.affix_form_semantics)

  def rank_mergers(self, sort_key="ddiff") -> Sequence[Dict[str, Any]]:
    assert sort_key in ["hdiff", "ddiff", "rdiff"]
    h_orig, d_orig, r_orig = self.compute_entropy()
    forms = list(self.affix_form_semantics.keys())
    result = []
    for form1 in forms:
      for form2 in forms:
        if form1 == form2:
          continue
        copy = deepcopy(self)
        copy.replace_all(form1, form2)
        h, d, r = copy.compute_entropy()
        result.append(
          {
            "hdiff": h - h_orig,
            "ddiff": d - d_orig,
            "rdiff": r - r_orig,
            "old": form1,
            "new": form2,
            "paradigm": copy,
          }
        )
    return sorted(result, key=lambda x: x[sort_key])


class InflectedWord(ParadigmInstance):
  def __init__(
      self,
      features: Sequence[Feature],
      lexeme_probability: float=0.0,
      affix_type="suffix",
  ):
    super(InflectedWord, self).__init__(features, affix_type)
    self.stem_forms = collections.defaultdict(list)
    self.semantics_to_stem_form = collections.defaultdict(str)
    self.lexeme_probability = lexeme_probability

  def set_stem_form(self, form: str, slots: Sequence[str]=[]) -> None:
    if slots:
      for feature in slots:
        old_form = self.semantics_to_stem_form[feature]
        if old_form:
          self.stem_forms[old_form].remove(feature)
        self.stem_forms[form].append(feature)
        self.semantics_to_stem_form[feature] = form
    else:
      for feature in self.feature_values:
        self.stem_forms[form].append(feature)
        self.semantics_to_stem_form[feature] = form

  def gen_forms(self) -> Sequence[Tuple[str]]:
    features_and_forms = []
    for feature in self.feature_values:
      stem = self.semantics_to_stem_form[feature]
      affix = self.semantics_to_inflection[feature]
      if self.affix_type == "suffix":
        form = f"{stem}{MORPH_BOUNDARY}{affix}"
      elif self.affix_type == "prefix":
        form = f"{affix}{MORPH_BOUNDARY}{stem}"
      else:
        raise Exception("Infixes and circumfixes not yet handled")
      features_and_forms.append((feature, form))
    return features_and_forms

  def stem_signature(self) -> Sequence[int]:
    return self._signature(self.semantics_to_stem_form)

  def compute_synonymy(self) -> int:
    return len(set(self.stem_signature())) - 1
