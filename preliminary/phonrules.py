# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Phonological rules."""

from typing import Optional, Sequence

import ipa
import pynini as py

from pynini.lib import byte
from pynini.lib import rewrite

# TODO(rws): We should merge this with what we are doing for ConLang.


RULES = {}


class Rule:
  """Container for phonological rule."""

  def __init__(
      self,
      tau: py.FstLike,
      lamda: py.FstLike,
      rho: py.FstLike,
      sigma_star: Optional[py.FstLike]=None,
      name: str = "",
      direction: str = "ltr",
  ) -> None:
    if not sigma_star:
      sigma_star = py.closure(byte.BYTE)
    self._rule = py.cdrewrite(tau, lamda, rho, sigma_star, direction=direction)
    self.name = name
    if self.name != "":
      RULES[self.name] = self

  def __repr__(self):
    return f"<RULE '{self.name}'>"

  @property
  def rule(self) -> py.FstLike:
    return self._rule

  def apply(self, string: str) -> py.FstLike:
    return string @ self._rule

  def tolist(self, string) -> Sequence[str]:
    return list(self.apply(string).paths().ostrings())

  def tostring(self, string) -> str:
    return self.tolist(string)[0]


class Cascade(Rule):
  """Cascade of rules."""
  def __init__(
      self,
      *rules: Sequence[Rule],
  ) -> None:
    self._rules = rules
    self.num_rules = len(self._rules)
    self.rule_names = [r.name for r in self._rules]

  def __repr__(self):
    return f"<Cascade: {', '.join(self.rule_names)}>"


  def apply(self, string: str) -> py.FstLike:
    output = string
    for r in self._rules:
      output = r.apply(output)
    return output
