"""Test for Korean -ka Subject Marker."""

import core.forms.classify_environments as ce
import core.forms.form_classifier as fc
import core.phonology.phonrules as ph
import csv
import korean as k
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
    with open(f"{base}/nouns.tsv") as stream:
      reader = csv.reader(stream, delimiter="\t", quotechar='"')
      cls.nouns = [r[1].strip() for r in reader]

  def collect_training(self, inputs, outputs, environments):
    return ph.TreeRule.create_training_and_classifier(
      inputs=inputs,
      outputs=outputs,
      environments=environments,
      change="+ka",
      nochange="-i",
      name="Nominative Marker",
      accessor=k.nominative_change,
      matchers=k.classifier_fine.matchers,
      classifier=k.classifier_fine,
      splitter=k.splitter,
      assembler=k.assembler,
      replacer=k.replacer,
    )

  def test_basis(self) -> None:
    cascade = Cascade(k.OFFGLIDING, k.KA)
    # Mimicking what the DecisionTreeSimplify compression will do:
    iforms = [f"{n}+í" for n in self.nouns]
    oforms = [cascade.tostring(f) for f in iforms]
    inputs = ["í" for _ in iforms]
    outputs = []
    environments = []
    for form in oforms:
      env, a2 = stem_and_affix(form, boundary="+")
      outputs.append(a2)
      environments.append(env)
    _, _, classifier, rule = self.collect_training(
      inputs,
      outputs,
      environments,
    )
    some_have_ka = False
    for i, o in zip(iforms, oforms):
      ro = rule.tostring(i)
      if ro.endswith("+ka"):
        self.assertEqual(o, ro)
        some_have_ka = True
    self.assertTrue(some_have_ka)
    if PLOT.value:
      classifier.plot()


if __name__ == "__main__":
  absltest.main()
