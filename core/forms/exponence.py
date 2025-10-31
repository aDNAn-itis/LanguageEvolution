"""Implementation of exponence, given a set of features, and their values.

TODO(rws): Perhaps use Pynini's feature implementation?
"""

from collections import defaultdict
from core.phonology.phonemes import MORPH_BOUNDARY
from itertools import product
from math import prod
from typing import Sequence, Tuple


def _form_to_sequence(form):
  return form.split(MORPH_BOUNDARY)


def _sequence_to_form(sequence):
  return MORPH_BOUNDARY.join(sequence)


def unify(form1: str, form2: str, override: str="") -> str:
  f1 = _form_to_sequence(form1)
  f2 = _form_to_sequence(form2)
  assert len(f1) == len(f2)
  result = []
  for i in range(len(f1)):
    if f1[i] and not f2[i]:
      result.append(f1[i])
    elif f2[i] and not f1[i]:
      result.append(f2[i])
    elif f1[i] == f2[i]:
      result.append(f1[i])
    elif override:
      if override == "first":
        result.append(f1[i])
      else:
        result.append(f2[i])
    else:
      raise Exception(f"Unification error: {form1} U {form2}")
  return _sequence_to_form(result)


class Feature:
  def __init__(
      self,
      name: str,
      values: Sequence[str],
      forms: Sequence[str],
      freqs: Sequence[float],
      num_positions: int,
  ):
    assert len(values) == len(forms)
    assert len(values) == len(freqs)
    assert len(set(values)) == len(values)
    for form in forms:
      assert num_positions == len(_form_to_sequence(form))
    self.num_positions = num_positions
    self.name = name
    self.values = values
    self.forms = forms
    tot = sum(freqs)
    self.probs = [f/tot for f in freqs]
    self.value_to_exponence = {}
    for i, value in enumerate(self.values):
      self.value_to_exponence[value] = forms[i]
    self.num_values = len(self.values)
    self.sort = self.__repr__()

  def __repr__(self):
    return f"[{self.name}: {self.values}]"

  def __call__(self, value):
    return self.value_to_exponence[value]

  def value(self, value):
    return f"{self.name}={value}"

  def value_prob(self, value):
    return self.probs[self.values.index(value)]


class Exponence:
  def __init__(
      self,
      features: Sequence[Feature],
      first_wins: bool=False,
  ):
    self.features = sorted(features, key=lambda f: f.sort)
    self.num_positions = self.features[0].num_positions
    for feature in self.features[1:]:
      assert feature.num_positions == self.num_positions
    self.first_wins = first_wins
    self._gen_forms()

  def _gen_forms(self):
    self.forms = []
    self.featvals = []
    self.probs = []
    values = [f.values for f in self.features]
    for combo in product(*values):
      form = [""] * self.num_positions
      form = _sequence_to_form(form)
      featvals = []
      probs = []
      for i, value in enumerate(combo):
        exponent = self.features[i](value)
        form = unify(
          form,
          exponent,
          override="first" if self.first_wins else "second",
        )
        featvals.append(self.features[i].value(value))
        probs.append(self.features[i].value_prob(value))
      self.probs.append(prod(probs))
      self.featvals.append(",".join(featvals))
      self.forms.append(form)

  def exponent(self, featvals):
    try:
      return self.forms[self.featvals.index(featvals)]
    except ValueError:
      return ""

  def prob(self, featvals):
    try:
      return self.probs[self.featvals.index(featvals)]
    except ValueError:
      return -1

# TODO(rws): This is problematic since in the test example of
# test_multiple_exponence, we lose
#
# case=acc,number=sg -> o+m+s
#
# which becomes
#
# case=acc,number=sg -> o+m+
#
# But this is because the s part of the accusative gets overridden in the plural
# with k, so we cannot retrieve the underlying +m+s.


def reconstruct_exponence(featvals: Sequence[str], forms: Sequence[str]):
  """Reconstruct Exponence from a set of feature-value pairs and forms."""
  assert len(featvals) == len(forms)
  stats = defaultdict(set)
  for featval, form in zip(featvals, forms):
    combos = [
      _sequence_to_form(s) for s in
      product(*[tuple(set(["", s])) for s in form.split(MORPH_BOUNDARY)])
    ]
    for combo in combos:
      for fv in featval.split(","):
        stats[combo].add(fv)
  for combo in stats:
    feats = stats[combo]
    counts = defaultdict(int)
    for f in feats:
      counts[f.split("=")[0]] += 1
    new_feats = []
    for f in feats:
      if counts[f.split("=")[0]] == 1:
        new_feats.append(f)
    stats[combo] = new_feats

  feat2combo = defaultdict(list)
  for combo in stats:
    if len(stats[combo]) == 1:
      feat2combo[stats[combo][0]].append(combo)
  final_feats = []
  for feat in feat2combo:
    new_combo = feat2combo[feat][0]
    new_combos = []
    for combo in feat2combo[feat][1:]:
      new_combo = unify(new_combo, combo, override="first")
    new_combos.append(new_combo)
    final_feats.append((feat, new_combos))
  featval = defaultdict(lambda: defaultdict(str))
  for feat, combos in final_feats:
    f, v = feat.split("=")
    featval[f][v] = combos[0]
  features = []
  for feat in featval:
    values = list(featval[feat].keys())
    forms = []
    for value in values:
      forms.append(featval[feat][value])
    feature = Feature(
      name=feat,
      values=values,
      forms=forms,
      freqs=[1] * len(forms),
      num_positions=len(_form_to_sequence(forms[0]))
    )
    features.append(feature)
  return Exponence(features=features)
