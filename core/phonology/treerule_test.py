"""Test for phonology."""

import core.phonology.phonemes as ph
import core.phonology.treerule as t
import pynini as py
import random

from absl import flags
from absl import logging
from absl.testing import absltest


PLOT = flags.DEFINE_bool("plot", False, "Plot the tree(s).")


class TreeRuleTester(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    vowel_final = ph.SIGMA_STAR + ph.VOWELS
    obstruent_final = ph.SIGMA_STAR + py.union(*"pbtdkgfvθðxɣ")
    nasal_final = ph.SIGMA_STAR + py.union(*"mnŋ")
    cls.environment_classifier = t.EnvironmentClassifier(
      {
        "OBSTRUENT_FINAL": obstruent_final,
        "VOWEL_FINAL": vowel_final,
        "NASAL_FINAL": nasal_final,
      }
    )

    def mutation_class(s):
      if s[0] in "ptk":
        return "UNMUTATED"
      if s[0] in "fθx":
        return "LENITED"
      if s[0] in "bdg":
        return "VOICED"
      return t.OUT_OF_DOMAIN

    cls.replacer = t.Replacer(
      base_class="UNMUTATED",
      target_classifier=mutation_class,
      target_target=lambda s: s[0],
      target_assembler=lambda x, s: x + s[1:],
    )
    cls.replacer.add_mapping("ptk", "fθx", "LENITED")
    cls.replacer.add_mapping("ptk", "bdg", "VOICED")

    cls.data_manipulator = t.DataManipulator(
      environment_classifier=cls.environment_classifier,
      splitter=lambda x: x.split("+"),
      assembler=lambda x, y: f"{x}+{y}",
      replacer=cls.replacer,
    )
    cls.data = []
    for base in ["ak", "it", "op", "ek", "uk"]:
      for suffix in ["pa", "ti", "ko", "la"]:
        cls.data.append(f"{base}+{suffix}")
    for base in ["a", "i", "o", "e", "u"]:
      for suffix in ["fa", "θi", "xo", "la"]:
        cls.data.append(f"{base}+{suffix}")
    for base in ["am", "in", "oŋ", "eŋ", "um"]:
      for suffix in ["ba", "di", "go", "la"]:
        cls.data.append(f"{base}+{suffix}")
    for base in ["al", "il", "or", "el", "ul"]:
      for suffix in ["pa", "ti", "ko", "la"]:
        cls.data.append(f"{base}+{suffix}")
    random.seed(len(cls.data))
    random.shuffle(cls.data)

  def test_simple(self) -> None:
    """Simple tree rule."""
    (
      environments_and_targets,
      tree,
      rule,
    ) = t.TreeRule.create_training_and_classifier(
      self.data,
      self.data_manipulator,
    )
    self.assertEqual(rule.tostring("fo+pa"), "fo+fa")
    self.assertEqual(rule.tostring("fo+ba"), "fo+fa")
    self.assertEqual(rule.tostring("fo+fa"), "fo+fa")
    self.assertEqual(rule.tostring("fon+pa"), "fon+ba")
    self.assertEqual(rule.tostring("fon+ba"), "fon+ba")
    self.assertEqual(rule.tostring("fon+fa"), "fon+ba")
    self.assertEqual(rule.tostring("fol+pa"), "fol+pa")
    self.assertEqual(rule.tostring("fol+ba"), "fol+pa")
    self.assertEqual(rule.tostring("fol+fa"), "fol+pa")
    self.assertNotEqual(rule.tostring("fol+fa"), "fol+fa")
    self.assertEqual(rule.tostring("fol+la"), "fol+la")
    self.assertEqual(rule.tostring("fo+la"), "fo+la")
    self.assertEqual(rule.tostring("fon+la"), "fon+la")
    if PLOT.value:
      tree.plot()


if __name__ == "__main__":
    absltest.main()
