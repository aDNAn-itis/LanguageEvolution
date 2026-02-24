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
from core.forms.utils import stem_and_affix
from core.phonology.phonrules import Cascade, RULES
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

  def test_udire(self) -> None:
    forms = []
    for f in lat.FEATS:
      forms.append(
        lat.UDIRE_RULE.tostring(
          lat.ROMANCE_CASCADE.tostring(
            lat.verb_form("aud/3a", f),
          )
        )
      )
    self.assertEqual(forms[3], "ud+`imo")
    self.assertEqual(forms[4], "ud+`ite")

  def test_signatures(self) -> None:
    cascade = Cascade(lat.AMBULARE_RULE, lat.ISC_AUGMENT_RULE)
    sigs = defaultdict(int)
    for verb in self.forms:
      forms = [lat.ROMANCE_CASCADE.tostring(f) for f in verb]
      forms = [cascade.tostring(f) for f in forms]
      sigs[sig(forms)] += 1
    self.assertEqual(sigs["000110111111"], 278)

  def test_palatalization(self) -> None:
    golden = [
      "impart`isk+o",
      "impart`iʃ+is",
      "impart`iʃ+e",
      "impartiʃ+`imo",
      "impartiʃ+`ite",
      "impart`isk+ono",
      "impartiʃ+i`evo",
      "impartiʃ+i`evas",
      "impartiʃ+i`evat",
      "impartiʃ+iev`amo",
      "impartiʃ+iev`ate",
      "impartiʃ+i`evano",
      "praesadʒ`isk+o",
      "praesadʒ`iʃ+is",
      "praesadʒ`iʃ+e",
      "praesadʒiʃ+`imo",
      "praesadʒiʃ+`ite",
      "praesadʒ`isk+ono",
      "praesadʒiʃ+i`evo",
      "praesadʒiʃ+i`evas",
      "praesadʒiʃ+i`evat",
      "praesadʒiʃ+iev`amo",
      "praesadʒiʃ+iev`ate",
      "praesadʒiʃ+i`evano",
      "erud`isk+o",
      "erud`iʃ+is",
      "erud`iʃ+e",
      "erudiʃ+`imo",
      "erudiʃ+`ite",
      "erud`isk+ono",
      "erudiʃ+i`evo",
      "erudiʃ+i`evas",
      "erudiʃ+i`evat",
      "erudiʃ+iev`amo",
      "erudiʃ+iev`ate",
      "erudiʃ+i`evano",
      "fartʃ`isk+o",
      "fartʃ`iʃ+is",
      "fartʃ`iʃ+e",
      "fartʃiʃ+`imo",
      "fartʃiʃ+`ite",
      "fartʃ`isk+ono",
      "fartʃiʃ+i`evo",
      "fartʃiʃ+i`evas",
      "fartʃiʃ+i`evat",
      "fartʃiʃ+iev`amo",
      "fartʃiʃ+iev`ate",
      "fartʃiʃ+i`evano",
      "ord`isk+o",
      "ord`iʃ+is",
      "ord`iʃ+e",
      "ordiʃ+`imo",
      "ordiʃ+`ite",
      "ord`isk+ono",
      "ordiʃ+i`evo",
      "ordiʃ+i`evas",
      "ordiʃ+i`evat",
      "ordiʃ+iev`amo",
      "ordiʃ+iev`ate",
      "ordiʃ+i`evano",
      "barr`isk+o",
      "barr`iʃ+is",
      "barr`iʃ+e",
      "barriʃ+`imo",
      "barriʃ+`ite",
      "barr`isk+ono",
      "barriʃ+i`evo",
      "barriʃ+i`evas",
      "barriʃ+i`evat",
      "barriʃ+iev`amo",
      "barriʃ+iev`ate",
      "barriʃ+i`evano",
      "grunɲ`isk+o",
      "grunɲ`iʃ+is",
      "grunɲ`iʃ+e",
      "grunɲiʃ+`imo",
      "grunɲiʃ+`ite",
      "grunɲ`isk+ono",
      "grunɲiʃ+i`evo",
      "grunɲiʃ+i`evas",
      "grunɲiʃ+i`evat",
      "grunɲiʃ+iev`amo",
      "grunɲiʃ+iev`ate",
      "grunɲiʃ+i`evano",
      "lardʒ`isk+o",
      "lardʒ`iʃ+is",
      "lardʒ`iʃ+e",
      "lardʒiʃ+`imo",
      "lardʒiʃ+`ite",
      "lardʒ`isk+ono",
      "lardʒiʃ+i`evo",
      "lardʒiʃ+i`evas",
      "lardʒiʃ+i`evat",
      "lardʒiʃ+iev`amo",
      "lardʒiʃ+iev`ate",
      "lardʒiʃ+i`evano",
      "flor`isk+o",
      "flor`iʃ+is",
      "flor`iʃ+e",
      "floriʃ+`imo",
      "floriʃ+`ite",
      "flor`isk+ono",
      "floriʃ+i`evo",
      "floriʃ+i`evas",
      "floriʃ+i`evat",
      "floriʃ+iev`amo",
      "floriʃ+iev`ate",
      "floriʃ+i`evano",
      "diskwir`isk+o",
      "diskwir`iʃ+is",
      "diskwir`iʃ+e",
      "diskwiriʃ+`imo",
      "diskwiriʃ+`ite",
      "diskwir`isk+ono",
      "diskwiriʃ+i`evo",
      "diskwiriʃ+i`evas",
      "diskwiriʃ+i`evat",
      "diskwiriʃ+iev`amo",
      "diskwiriʃ+iev`ate",
      "diskwiriʃ+i`evano",
    ]
    for i, (_, o) in enumerate(lat.create_isc_augment()):
      o = lat.PALATALIZATION_CASCADE.tostring(o)
      self.assertEqual(o, golden[i])


if __name__ == "__main__":
  absltest.main()
