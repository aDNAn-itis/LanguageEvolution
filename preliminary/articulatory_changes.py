import phonemes as ph
import phonrules as rules
import pynini as py

from absl import logging
from typing import Sequence


class ArticulatoryChange:

  def __init__(self, inputs, outputs):
    if len(inputs) != len(outputs):
      logging.warning(f"{len(inputs)=} != {len(outputs)=}, truncating")
    self.table = {i: o for i, o in zip(inputs, outputs)}

  @property
  def as_list(self):
    return [(i, o) for i, o in self.table.items()]

  @property
  def as_fst(self):
    return py.union(*[py.cross(i, o) for i, o in self.table.items()]).optimize()


_VSTOPS = ["b", "d", "g"]
_VFRICS = ["v", "ð", "ɣ"]
_UVFRICS = ["f", "θ", "x"]

SPIRANTIZATION = ArticulatoryChange(
  ["p", "t", "k", "b", "d", "g"],
  _UVFRICS + _VFRICS,
)

CONSONANT_VOICING = ArticulatoryChange(
  ["p", "t", "k", "f", "θ", "x"],
  _VSTOPS + _VFRICS,
)

CONSONANT_DEVOICING = ArticulatoryChange(
  ["b", "d", "g", "v", "ð", "ɣ"],
  ["p", "t", "k", "f", "θ", "x"],
)

LENITION_1 = SPIRANTIZATION

LENITION_2 = ArticulatoryChange(
  ["p", "t", "k", "b", "d", "g"],
  _VSTOPS + _VFRICS,
)

FORTITION = ArticulatoryChange(
  ["b", "d", "g", "v", "ð", "ɣ", "j", "w"],
  ["p", "t", "k", "f", "θ", "x", "g", "b"],
)

NASAL_TO_LABIAL = ArticulatoryChange(["m", "n", "ŋ"], ["m", "m", "m"])

NASAL_TO_APICAL = ArticulatoryChange(["m", "n", "ŋ"], ["n", "n", "n"])

NASAL_TO_VELAR = ArticulatoryChange(["m", "n", "ŋ"], ["ŋ", "ŋ", "ŋ"])

VOWEL_REDUCTION = ArticulatoryChange(
  ["a", "e", "i", "o", "u", "y", "œ"],
  ["ə", "ɨ", "ɨ", "ə", "ʉ", "ɨ", "ə"],
)

SCHWA_DELETION = ArticulatoryChange(["ə", "ɨ", "ʉ"], ["", "", ""])

VOWEL_FRONTING = ArticulatoryChange(["a", "o", "u"], ["e", "œ", "y"])

VOWEL_ROUNDING = ArticulatoryChange(["a", "e", "i"], ["o", "œ", "y"])


class ChangeEnvironment:

  def __init__(self, left, right):
    if isinstance(left, str):
      self.left = py.accep(left)
    elif isinstance(left, py.Fst):
      self.left = left
    else:
      raise NotImplementedError(f"Bad type for left: {left}")
    self.left = self.left.optimize()
    if isinstance(right, str):
      self.right = py.accep(right)
    elif isinstance(right, py.Fst):
      self.right = right
    else:
      raise NotImplementedError(f"Bad type for right: {right}")
    self.right = self.right.optimize()


_C_STAR = py.closure(ph.CONSONANTS)
_V = ph.VOWELS
_ACC = ph.ACCENTS
_MORPHQ = py.accep(ph.MORPH_BOUNDARY).ques

WEAKENING_ENVIRONMENT = ChangeEnvironment(_ACC + _V + _MORPHQ, _MORPHQ + _V)

REDUCTION_ENVIRONMENT = ChangeEnvironment(
  _ACC + _V + _C_STAR + _MORPHQ + _C_STAR,
  "",
)

FRONTING_ENVIRONMENT = ChangeEnvironment(
  "",
  _MORPHQ + _C_STAR + _ACC.ques + py.union("i", "y", "j"),
)

ROUNDING_ENVIRONMENT = ChangeEnvironment(
  "",
  _MORPHQ + _C_STAR + _ACC.ques + py.union("o", "u", "w"),
)

NULL_ENVIRONMENT = ChangeEnvironment("", "")


class BuildRule:
  def __init__(
      self,
      change: ArticulatoryChange,
      environment: ChangeEnvironment,
      name: str,
      direction: str="ltr",
  ):
    self.rule = rules.Rule(
      tau=change.as_fst,
      lamda=environment.left,
      rho=environment.right,
      sigma_star=ph.SIGMA_STAR,
      name=name,
      direction=direction,
    )

  def apply(self, string: str) -> py.FstLike:
    return self.rule.apply(string)

  def tolist(self, string) -> Sequence[str]:
    return list(self.apply(string).paths().ostrings())

  def tostring(self, string) -> str:
    return self.tolist(string)[0]
