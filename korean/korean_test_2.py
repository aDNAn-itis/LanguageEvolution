"""Test for Korean -ka Subject Marker."""

import core.forms.classify_environments as ce
import core.forms.form_classifier as fc
import core.phonology.phonrules as ph
import core.phonology.treerule as t
import korean_2 as k
import pathlib
import pynini as py

from absl import flags
from absl.testing import absltest
from core.forms.utils import stem_and_affix
from core.phonology.phonrules import Cascade
from typing import Sequence, Tuple

PLOT = flags.DEFINE_bool("plot", False, "Plot trees")


class SubjectMarkerTester(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    base = pathlib.Path(__file__).parent.resolve()
    with open(f"{base}/nouns.txt") as fp:
      cls.nouns = [n.strip() for n in fp.readlines()]
    with open(f"{base}/test_examples.txt") as fp:
      cls.test_examples = [n.strip() for n in fp.readlines()]
    with open(f"{base}/test_weights.txt") as fp:
      cls.weights = [float(w) for w in fp.readlines()]

  def test_basis(self) -> None:
    cascade = Cascade(k.NOMINATIVE_I, k.SURFACE, k.KA)
    # Mimicking what the DecisionTreeSimplify compression will do:
    iforms = [f"{n}+í" for n in self.nouns]
    oforms = [cascade.tostring(f) for f in iforms]
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=oforms,
      data_manipulator=k.DATA_MANIPULATOR_FINE,
    )
    some_have_ka = False
    for i, o in zip(iforms, oforms):
      ro = rule.tostring(i)
      if ro.endswith("+ka"):
        self.assertTrue(o.endswith("+ka"))
        some_have_ka = True
    self.assertTrue(some_have_ka)
    self.assertEqual(rule.tostring("mǒy+"), "mǒy+ka")
    self.assertEqual(rule.tostring("mǒm+í"), "mǒm+í")
    self.assertEqual(rule.tostring("mǒm+ka"), "mǒm+í")
    if PLOT.value:
      tree.plot()

  def test_examples_from_run_with_weights(self) -> None:
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=self.test_examples,
      data_manipulator=k.DATA_MANIPULATOR_FINE,
      sample_weights=self.weights,
    )
    self.assertEqual(rule.tostring("mǒy+ka"), "mǒy+")
    if PLOT.value:
      tree.plot()

  def test_examples_from_run_without_weights(self) -> None:
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=self.test_examples,
      data_manipulator=k.DATA_MANIPULATOR_FINE,
      sample_weights=None,
    )
    self.assertEqual(rule.tostring("mǒy+"), "mǒy+ka")
    if PLOT.value:
      tree.plot()


if __name__ == "__main__":
  absltest.main()
