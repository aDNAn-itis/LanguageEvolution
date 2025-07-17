# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Test for language utilities."""

import os

import articulatory_changes as ac
import phonrules as r

from absl import app
from absl import flags
from absl import logging
from absl.testing import absltest


def _apply(change, inp):
  return list((inp @ change.as_fst).paths().ostrings())[0]


class ArticulatoryChangesTester(absltest.TestCase):

  def test_changes(self) -> None:
    """Tester for various articulatory changes."""
    self.assertEqual(_apply(ac.LENITION_1, "t"), "θ")
    self.assertEqual(_apply(ac.LENITION_2, "t"), "d")
    self.assertEqual(_apply(ac.FORTITION, "j"), "g")
    self.assertEqual(_apply(ac.NASAL_TO_VELAR, "n"), "ŋ")
    self.assertEqual(_apply(ac.VOWEL_REDUCTION, "a"), "ə")
    self.assertEqual(_apply(ac.SCHWA_DELETION, "ə"), "")
    self.assertEqual(_apply(ac.VOWEL_FRONTING, "a"), "e")

  def test_rules(self) -> None:
    rule = ac.BuildRule(ac.LENITION_1, ac.WEAKENING_ENVIRONMENT, "Lenition")
    self.assertEqual(rule.tostring('"ap+a'), '"af+a')
    self.assertEqual(rule.tostring('"a+pa'), '"a+fa')
    self.assertEqual(rule.tostring('a+p"a'), 'a+p"a')
    rule = ac.BuildRule(ac.LENITION_2, ac.WEAKENING_ENVIRONMENT, "Lenition")
    self.assertEqual(rule.tostring('"ap+a'), '"ab+a')
    self.assertEqual(rule.tostring('"a+pa'), '"a+ba')
    self.assertEqual(rule.tostring('a+p"a'), 'a+p"a')
    rule = ac.BuildRule(
      ac.VOWEL_FRONTING,
      ac.FRONTING_ENVIRONMENT,
      "VowelFronting",
    )
    self.assertEqual(rule.tostring('"a+pi'), '"e+pi')
    self.assertEqual(rule.tostring('"u+pi'), '"y+pi')
    self.assertEqual(rule.tostring('u+p"i'), 'y+p"i')
    rule = ac.BuildRule(
      ac.VOWEL_ROUNDING,
      ac.ROUNDING_ENVIRONMENT,
      "VowelRounding",
    )
    self.assertEqual(rule.tostring('"a+po'), '"o+po')
    self.assertEqual(rule.tostring('e+p"o'), 'œ+p"o')
    self.assertEqual(rule.tostring('e+pw'), 'œ+pw')
    rule_vr = ac.BuildRule(
      ac.VOWEL_REDUCTION,
      ac.REDUCTION_ENVIRONMENT,
      "VowelReduction",
    )
    self.assertEqual(rule_vr.tostring('"a+pa'), '"a+pə')
    self.assertEqual(rule_vr.tostring('"apa'), '"apə')
    self.assertEqual(rule_vr.tostring('a+p"a'), 'a+p"a')
    rule_sd = ac.BuildRule(
      ac.SCHWA_DELETION,
      ac.NULL_ENVIRONMENT,
      "SchwaDeletion",
    )
    self.assertEqual(rule_sd.tostring('"a+pə'), '"a+p')
    cascade = r.Cascade(rule_vr.rule, rule_sd.rule)
    self.assertEqual(cascade.tostring('"a+pa'), '"a+p')


if __name__ == "__main__":
  absltest.main()
