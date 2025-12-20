"""Test for environment classifier."""

import core.forms.classify_environments as ce
import core.forms.form_classifier as fc

from absl import flags
from absl import logging
from absl.testing import absltest
from core.lexicon import templates as t
from numpy import random
from typing import Sequence, Tuple
from utils import zipf


PLOT = flags.DEFINE_bool("plot", False, "Plot the trees")


def gen_forms():
  return t.template_to_list("S_CVCCVC")


class ClassifyEnvironmentsTester(absltest.TestCase):

  def test_easy_classification(self) -> None:
    stems =  ["g'ab\"o", "b'i", "b\"eg'o", "g'ab\"od", "b'id", "b\"eg'ok"]
    affixes = ["ka", "ka", "ka", "i", "i", "i"]
    ec = ce.EnvironmentClassifier(stems, affixes)
    if PLOT.value:
      ec.plot()
    self.assertEqual(ec.predict("kenp\"o"), "ka")
    self.assertEqual(ec.predict("d\"og'ok"), "i")

  def test_harder_classification(self) -> None:
    random.seed(10)
    stems =  [
      "n'a", "n'o", "b\"eg'o", "\"ak'o", "g'ab\"od", "b'id", "b\"eg'ok"
    ]
    affixes = ["ka", "ka", "ka", "ka", "i", "i", "i"]
    ec = ce.EnvironmentClassifier(stems, affixes)
    if PLOT.value:
      ec.plot()
    self.assertEqual(ec.predict("m\"ak'o"), "ka")
    self.assertEqual(ec.predict("d\"og'ok"), "i")

  def test_harder_classification_limit_depth(self) -> None:
    random.seed(10)
    stems =  ["n'a", "n'o", "b\"eg'o", "g'ab\"od", "b'id", "b\"eg'ok"]
    affixes = ["ka", "ka", "i", "i", "i", "i"]
    ec = ce.EnvironmentClassifier(stems, affixes, max_depth=1)
    if PLOT.value:
      ec.plot()
    self.assertEqual(ec.predict("kenp\"o"), "ka")
    self.assertEqual(ec.predict("d\"og'ok"), "i")

  def _build_larger_set(self) -> Tuple[Sequence[str]]:
    ntraining = 1000
    ntest = 100
    forms = gen_forms()
    random.shuffle(forms)
    train_stems = forms[:ntraining]
    affixes = []
    for t in train_stems:
      if fc.classify_form(t)["VOWEL_FINAL"]:
        affix = str(random.choice(["ka", "ka", "ka", "i"]))
      else:
        affix = str(random.choice(["i", "i", "i", "ka"]))
      affixes.append(affix)
    train_forms = [f"{t}+{a}" for t, a in zip(train_stems, affixes)]
    test_stems_v_final = []
    test_stems_c_final = []
    for t in forms[ntraining:]:
      if fc.classify_form(t)["VOWEL_FINAL"]:
        test_stems_v_final.append(t)
      else:
        test_stems_c_final.append(t)
      if (
          len(test_stems_c_final) >= ntest / 2 and
          len(test_stems_v_final) >= ntest
      ):
        break
    test_stems = (
      test_stems_v_final[:int(ntest / 2)] + test_stems_c_final[:int(ntest / 2)]
    )
    return train_stems, affixes, train_forms, test_stems

  def test_random_generation(self) -> None:
    random.seed(10)
    train_stems, affixes, train_forms, test_stems = self._build_larger_set()
    ec = ce.EnvironmentClassifier(train_stems, affixes)
    if PLOT.value:
      ec.plot()
    results = [f"{e}+{ec.predict(e)}" for e in test_stems]
    self.assertIn("w'œðja+i", train_forms)
    self.assertIn("m'uxhag+ka", train_forms)
    for form in results:
      e, a = form.split("+")
      if fc.classify_form(e)["VOWEL_FINAL"]:
        self.assertEqual(a, "ka")
      else:
        self.assertEqual(a, "i")

  def test_random_generation_shallower(self) -> None:
    random.seed(10)
    train_stems, affixes, train_forms, test_stems = self._build_larger_set()
    ec = ce.EnvironmentClassifier(train_stems, affixes, max_depth=1)
    if PLOT.value:
      ec.plot()
    results = [f"{e}+{ec.predict(e)}" for e in test_stems]
    self.assertIn("w'œðja+i", train_forms)
    self.assertIn("m'uxhag+ka", train_forms)
    for form in results:
      e, a = form.split("+")
      if fc.classify_form(e)["VOWEL_FINAL"]:
        self.assertEqual(a, "ka")
      else:
        self.assertEqual(a, "i")

  def test_random_generation_sample_weights(self) -> None:
    random.seed(10)
    train_stems, affixes, train_forms, test_stems = self._build_larger_set()
    sample_weights = zipf(len(affixes))
    ec = ce.EnvironmentClassifier(train_stems, affixes, sample_weights=sample_weights)
    if PLOT.value:
      ec.plot()
    results = [f"{e}+{ec.predict(e)}" for e in test_stems]
    self.assertIn("w'œðja+i", train_forms)
    self.assertIn("m'uxhag+ka", train_forms)
    for form in results:
      e, a = form.split("+")
      if fc.classify_form(e)["VOWEL_FINAL"]:
        self.assertEqual(a, "ka")
      else:
        self.assertEqual(a, "i")


if __name__ == "__main__":
  absltest.main()
