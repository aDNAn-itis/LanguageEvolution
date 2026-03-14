"""Test for Latin to Italian"""

import core.phonology.phonrules as ph
import core.phonology.treerule as t
import latin_to_romance as lat
import os
import pathlib
import pynini as py

from absl import flags
from absl.testing import absltest
from collections import defaultdict
from core.forms.morphology import Morphology
from core.forms.utils import stem_and_affix
from core.phonology.phonrules import Cascade, RULES
from pathlib import Path
from typing import Sequence, Tuple

GENDATA = flags.DEFINE_bool("gendata", False, "Generate test data")


def sig(forms):
  stems = [f.split("+")[0] for f in forms]
  idx = 0
  indices = {}
  signature = []
  for stem in stems:
    if stem not in indices:
      indices[stem] = idx
      idx += 1
    signature.append(indices[stem])
  return "".join([f"{i}" for i in signature])


class LatinTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.base = pathlib.Path(__file__).parent.resolve()
    with open(f"{cls.base}/verbs.txt") as fp:
      cls.verbs = [v.strip() for v in fp.readlines()]
    cls.forms = []
    for v in cls.verbs:
      forms = []
      for f in lat.FEATS:
        forms.append(lat.verb_form(v, f))
      cls.forms.append(forms)

  def test_verb_forms(self) -> None:
    testdata = os.path.join(f"{self.base}", "testdata", "forms.txt")
    if GENDATA.value:
      with open(testdata, "w") as fp:
        for verb in self.forms:
          for form in verb:
            fp.write(f"{form}\n")
    with open(testdata) as fp:
      golden = [f.strip() for f in fp.readlines()]
    forms = []
    for verb in self.forms:
      for form in verb:
        forms.append(form)
    for f, g in zip(forms, golden):
      self.assertEqual(f, g)

  def test_romance_forms(self) -> None:
    for verb in self.forms:
      forms = [lat.ROMANCE_CASCADE.tostring(f) for f in verb]
      self.assertTrue(forms[0].endswith("o"))
      self.assertTrue(forms[-1].endswith("no"))
      self.assertTrue(forms[-2].endswith("te"))
    self.assertEqual(lat.AMBULARE_RULE.tostring("amb`ul+ano"), "v`ad+ono")
    self.assertEqual(lat.ANTI_AMBULARE_RULE.tostring("v`ad+ono"), "amb`ul+ano")

  def test_isc_augment(self) -> None:
    for i, o in lat.create_isc_augment():
      self.assertEqual(lat.ISC_AUGMENT_RULE.tostring(i), o)

  def test_destress(self) -> None:
    self.assertEqual(lat.DESTRESS_RULE.tostring("amb`ul+ano"), "ambul+ano")

  def test_signatures(self) -> None:
    cascade = Cascade(lat.AMBULARE_RULE, lat.ISC_AUGMENT_RULE)
    sigs = defaultdict(int)
    for verb in self.forms:
      forms = [lat.ROMANCE_CASCADE.tostring(f) for f in verb]
      forms = [cascade.tostring(f) for f in forms]
      sigs[sig(forms)] += 1
    self.assertEqual(sigs["000110111111"], 278)

  def test_palatalization(self) -> None:
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("grunnisk+i`evas"),
      "grunɲiʃ+i`evas",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("praesag`isk+e"),
      "praesadʒ`iʃ+e",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("diskwir`isk+e"),
      "diskwir`iʃ+e",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("barrisk+i`evat"),
      "barriʃ+i`evat",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("praesagisk+i`evo"),
      "praesadʒiʃ+i`evo",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("largisk+iev`ate"),
      "lardʒiʃ+iev`ate",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("impartisk+i`evat"),
      "impartiʃ+i`evat",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("grunnisk+i`evat"),
      "grunɲiʃ+i`evat",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("erud`isk+e"),
      "erud`iʃ+e",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("praesagisk+i`evas"),
      "praesadʒiʃ+i`evas",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("florisk+i`evano"),
      "floriʃ+i`evano",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("florisk+iev`ate"),
      "floriʃ+iev`ate",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("erud`isk+e"),
      "erud`iʃ+e",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("barr`isk+o"),
      "barr`isk+o",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("grunnisk+iev`amo"),
      "grunɲiʃ+iev`amo",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("diskwirisk+i`evat"),
      "diskwiriʃ+i`evat",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("praesag`isk+is"),
      "praesadʒ`iʃ+is",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("ordisk+i`evo"),
      "ordiʃ+i`evo",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("erud`isk+e"),
      "erud`iʃ+e",
    )
    self.assertEqual(
      lat.PALATALIZATION_CASCADE.tostring("farkisk+iev`ate"),
      "fartʃiʃ+iev`ate",
    )

  def testStemClasses(self):
    with open(Path(__file__).parent.resolve() / "verbs.txt") as fp:
      stem_list = [s.strip() for s in fp.readlines()]
    m = Morphology(
      stem_list=stem_list,
      affix_list=[""],
      slot_frequencies=[1.0],
      cascade=[],
      seed=666,
    )
    m.set_lexeme_classes(lat.create_isc_classes)
    tab = m.lexemes_to_class
    self.assertEqual(len(tab) + sum(tab.values()), len(lat.ISC_STEMS))


if __name__ == "__main__":
  absltest.main()
