"""Test for Paradigm."""

# NB The following should not be needed if we have __init__.py so I need to
# figure out why having these does not work.
import os
import sys
sys.path.append(os.path.abspath("."))

import paradigms as p

from absl import app
from absl import flags
from absl import logging
from absl.testing import absltest

from phonology.phonemes import MORPH_BOUNDARY

VOLUME = flags.DEFINE_integer(
  "volume",
  1_000,
  "Number of paradigms to create en masse to test capacity.",
)

SANSKRIT_ADJECTIVE_ENDINGS = [
  ("cas=nom,gen=mas,num=sg", "as"),
  ("cas=voc,gen=mas,num=sg", "a"),
  ("cas=acc,gen=mas,num=sg", "am"),
  ("cas=ins,gen=mas,num=sg", "ena"),
  ("cas=dat,gen=mas,num=sg", "āya"),
  ("cas=abl,gen=mas,num=sg", "āt"),
  ("cas=gen,gen=mas,num=sg", "asya"),
  ("cas=loc,gen=mas,num=sg", "e"),
  ("cas=nom,gen=fem,num=sg", "ā"),
  ("cas=voc,gen=fem,num=sg", "e"),
  ("cas=acc,gen=fem,num=sg", "ām"),
  ("cas=ins,gen=fem,num=sg", "ayā"),
  ("cas=dat,gen=fem,num=sg", "āyai"),
  ("cas=abl,gen=fem,num=sg", "āyās"),
  ("cas=gen,gen=fem,num=sg", "āyās"),
  ("cas=loc,gen=fem,num=sg", "āyām"),
  ("cas=nom,gen=neu,num=sg", "am"),
  ("cas=voc,gen=neu,num=sg", "am"),
  ("cas=acc,gen=neu,num=sg", "am"),
  ("cas=ins,gen=neu,num=sg", "ena"),
  ("cas=dat,gen=neu,num=sg", "āya"),
  ("cas=abl,gen=neu,num=sg", "āt"),
  ("cas=gen,gen=neu,num=sg", "asya"),
  ("cas=loc,gen=neu,num=sg", "e"),
  ("cas=nom,gen=mas,num=du", "au"),
  ("cas=voc,gen=mas,num=du", "au"),
  ("cas=acc,gen=mas,num=du", "au"),
  ("cas=ins,gen=mas,num=du", "ābhyām"),
  ("cas=dat,gen=mas,num=du", "ābhyām"),
  ("cas=abl,gen=mas,num=du", "ābhyām"),
  ("cas=gen,gen=mas,num=du", "ayos"),
  ("cas=loc,gen=mas,num=du", "ayos"),
  ("cas=nom,gen=fem,num=du", "e"),
  ("cas=voc,gen=fem,num=du", "e"),
  ("cas=acc,gen=fem,num=du", "e"),
  ("cas=ins,gen=fem,num=du", "ābhyām"),
  ("cas=dat,gen=fem,num=du", "ābhyām"),
  ("cas=abl,gen=fem,num=du", "ābhyām"),
  ("cas=gen,gen=fem,num=du", "ayos"),
  ("cas=loc,gen=fem,num=du", "ayos"),
  ("cas=nom,gen=neu,num=du", "e"),
  ("cas=voc,gen=neu,num=du", "e"),
  ("cas=acc,gen=neu,num=du", "e"),
  ("cas=ins,gen=neu,num=du", "ābhyām"),
  ("cas=dat,gen=neu,num=du", "ābhyām"),
  ("cas=abl,gen=neu,num=du", "ābhyām"),
  ("cas=gen,gen=neu,num=du", "ayos"),
  ("cas=loc,gen=neu,num=du", "ayos"),
  ("cas=nom,gen=mas,num=pl", "ās"),
  ("cas=voc,gen=mas,num=pl", "ās"),
  ("cas=acc,gen=mas,num=pl", "ān"),
  ("cas=ins,gen=mas,num=pl", "ebhis"),
  ("cas=dat,gen=mas,num=pl", "ebhyas"),
  ("cas=abl,gen=mas,num=pl", "ebhyas"),
  ("cas=gen,gen=mas,num=pl", "ānām"),
  ("cas=loc,gen=mas,num=pl", "eșu"),
  ("cas=nom,gen=fem,num=pl", "ās"),
  ("cas=voc,gen=fem,num=pl", "ās"),
  ("cas=acc,gen=fem,num=pl", "ās"),
  ("cas=ins,gen=fem,num=pl", "ābhis"),
  ("cas=dat,gen=fem,num=pl", "ābhyas"),
  ("cas=abl,gen=fem,num=pl", "ābhyas"),
  ("cas=gen,gen=fem,num=pl", "ānām"),
  ("cas=loc,gen=fem,num=pl", "āsu"),
  ("cas=nom,gen=neu,num=pl", "āni"),
  ("cas=voc,gen=neu,num=pl", "āni"),
  ("cas=acc,gen=neu,num=pl", "āni"),
  ("cas=ins,gen=neu,num=pl", "ebhis"),
  ("cas=dat,gen=neu,num=pl", "ebhyas"),
  ("cas=abl,gen=neu,num=pl", "ebhyas"),
  ("cas=gen,gen=neu,num=pl", "ānām"),
  ("cas=loc,gen=neu,num=pl", "eșu"),
]

SIGNATURE = [
  0, 1, 2, 3, 4, 5, 6, 7,
  8, 7, 9, 10, 11, 12, 12, 13,
  2, 2, 2, 3, 4, 5, 6, 7,
  14, 14, 14, 15, 15, 15, 16, 16,
  7, 7, 7, 15, 15, 15, 16, 16,
  7, 7, 7, 15, 15, 15, 16, 16,
  17, 17, 18, 19, 20, 20, 21, 22,
  17, 17, 17, 23, 24, 24, 21, 25,
  26, 26, 26, 19, 20, 20, 21, 22,
]


class ParadigmTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.cas = p.Feature(
      "cas",
      ["nom", "voc", "acc", "ins", "dat", "abl", "gen", "loc"],
      relative_frequencies=[
        0.399, 0.084, 0.242, 0.082, 0.048, 0.011, 0.075, 0.059,
      ],
    )
    cls.gen = p.Feature(
      "gen",
      ["mas", "fem", "neu"],
      [0.621, 0.171, 0.208],
    )
    cls.num = p.Feature(
      "num",
      ["sg", "du", "pl"],
      relative_frequencies=[0.703, 0.047, 0.250],
    )


  def test_paradigm(self) -> None:
    # Probabilities from Milizia, 2013
    paradigm = p.Paradigm([self.cas, self.gen, self.num])
    self.assertAlmostEqual(
      paradigm.slot_probs["cas=acc,gen=neu,num=pl"],
      0.012584,
      5,
    )
    self.assertAlmostEqual(
      paradigm.slot_probs["cas=nom,gen=mas,num=sg"],
      0.17419,
      5,
    )
    self.assertAlmostEqual(
      paradigm.slot_probs["cas=voc,gen=mas,num=sg"],
      0.03667,
      5,
    )
    h, d, r = paradigm.compute_entropy()
    self.assertAlmostEqual(h, 4.8218, 4)
    self.assertAlmostEqual(d, 1.3481, 4)
    self.assertAlmostEqual(r, 0.2185, 4)

  def test_paradigm_instance_collapsed(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, _ in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, "ending")
    h, d, r = paradigm.compute_entropy()
    self.assertAlmostEqual(h, 0.0, 4)
    self.assertAlmostEqual(d, 0.0, 4)
    self.assertAlmostEqual(r, 0.0, 4)

  def test_paradigm_instance(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    forms = set([f for _, f in SANSKRIT_ADJECTIVE_ENDINGS])
    for f in forms:
      self.assertAlmostEqual(
        paradigm.affix_form_probs[f],
        sum([paradigm.slot_probs[s] for s in paradigm.affix_form_semantics[f]]),
        5,
      )
    h, d, r = paradigm.compute_entropy()
    self.assertAlmostEqual(h, 3.8551, 4)
    self.assertAlmostEqual(d, 0.8998, 4)
    self.assertAlmostEqual(r, 0.1892, 4)
    self.assertEqual(paradigm.affix_signature(), SIGNATURE)

  def test_paradigm_instance_change_slot(self) -> None:
    # Cf. Milizia (2015) p. 174, Table 9.3
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    original_h, original_d, original_r = paradigm.compute_entropy()
    fem_sg_oblique_case_syncretism = [
      ("cas=ins,gen=fem,num=sg", "āyās"),
      ("cas=dat,gen=fem,num=sg", "āyās"),
      ("cas=abl,gen=fem,num=sg", "āyās"),
      ("cas=gen,gen=fem,num=sg", "āyās"),
      ("cas=loc,gen=fem,num=sg", "āyās"),
    ]
    for f, e in fem_sg_oblique_case_syncretism:
      paradigm.set_affix_form(f, e)
    h, d, r = paradigm.compute_entropy()
    self.assertAlmostEqual(h - original_h, -0.0648, 4)
    self.assertAlmostEqual(d - original_d, -0.1051, 4)
    self.assertAlmostEqual(r - original_r, -0.0159, 4)

  def test_paradigm_instance_change_slot2(self) -> None:
    # Cf. Milizia (2015) p. 174, Table 9.3
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    original_h, original_d, original_r = paradigm.compute_entropy()
    self.assertEqual(paradigm.num_affixes, 27)
    fem_sg_oblique_case_syncretism = [
      ("cas=ins,gen=mas,num=sg", "āya"),
      ("cas=dat,gen=mas,num=sg", "āya"),
      ("cas=abl,gen=mas,num=sg", "āya"),
      ("cas=gen,gen=mas,num=sg", "āya"),
      ("cas=loc,gen=mas,num=sg", "āya"),
      ("cas=ins,gen=neu,num=sg", "āya"),
      ("cas=dat,gen=neu,num=sg", "āya"),
      ("cas=abl,gen=neu,num=sg", "āya"),
      ("cas=gen,gen=neu,num=sg", "āya"),
      ("cas=loc,gen=neu,num=sg", "āya"),
    ]
    for f, e in fem_sg_oblique_case_syncretism:
      paradigm.set_affix_form(f, e)
    self.assertEqual(paradigm.num_affixes, 24)
    h, d, r = paradigm.compute_entropy()
    self.assertAlmostEqual(h - original_h, -0.2862, 4)
    self.assertAlmostEqual(d - original_d, 0.1162, 4)
    self.assertAlmostEqual(r - original_r, 0.0324, 4)

  def test_paradigm_instance_replace_all(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    paradigm.replace_all("ābhyām", "ayos")
    self.assertEqual(paradigm.num_affixes, 26)
    h, d, r = paradigm.compute_entropy()
    self.assertAlmostEqual(h, 3.8422, 4)
    self.assertAlmostEqual(d, 0.8583, 4)
    self.assertAlmostEqual(r, 0.1826, 4)

  def test_rank_mergers(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    mergers = paradigm.rank_mergers(sort_key="rdiff")
    self.assertEqual(mergers[0]["old"], "ābhyas")
    self.assertEqual(mergers[0]["new"], "āsu")
    self.assertAlmostEqual(mergers[0]["ddiff"], -0.04940, 4)
    self.assertAlmostEqual(mergers[0]["rdiff"], -0.0083182, 4)
    self.assertEqual(mergers[-1]["old"], "am")
    self.assertEqual(mergers[-1]["new"], "as")
    self.assertAlmostEqual(mergers[-1]["ddiff"], 0.3288, 4)
    self.assertAlmostEqual(mergers[-1]["rdiff"], 0.0721, 4)
    mergers = paradigm.rank_mergers(sort_key="ddiff")
    self.assertEqual(mergers[0]["old"], "ābhyas")
    self.assertEqual(mergers[0]["new"], "āsu")
    self.assertAlmostEqual(mergers[0]["ddiff"], -0.04940, 4)
    self.assertAlmostEqual(mergers[0]["rdiff"], -0.0083182, 4)
    self.assertEqual(mergers[-1]["old"], "am")
    self.assertEqual(mergers[-1]["new"], "as")
    self.assertAlmostEqual(mergers[-1]["ddiff"], 0.3288, 4)
    self.assertAlmostEqual(mergers[-1]["rdiff"], 0.0721, 4)
    mergers = paradigm.rank_mergers(sort_key="hdiff")
    self.assertEqual(mergers[0]["old"], "as")
    self.assertEqual(mergers[0]["new"], "am")
    self.assertAlmostEqual(mergers[0]["ddiff"], 0.3288, 4)
    self.assertAlmostEqual(mergers[0]["rdiff"], 0.0721, 4)
    self.assertEqual(mergers[-1]["old"], "āsu")
    self.assertEqual(mergers[-1]["new"], "ābhyas")
    self.assertAlmostEqual(mergers[-1]["ddiff"], -0.0494, 4)
    self.assertAlmostEqual(mergers[-1]["rdiff"], -0.0083, 4)

  def test_almost_full_reduction(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    while paradigm.num_affixes > 2:
      mergers = paradigm.rank_mergers(sort_key="rdiff")
      paradigm = mergers[0]["paradigm"]
    self.assertEqual(list(paradigm.affix_form_semantics.keys())[0], "ās")
    self.assertEqual(list(paradigm.affix_form_semantics.keys())[1], "āni")

  def test_ambiguity(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    h, a = paradigm.compute_ambiguity()
    self.assertAlmostEqual(h, -6.1699, 4)
    self.assertAlmostEqual(a, 1 / len(paradigm.slot_probs), 4)
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    h, a = paradigm.compute_ambiguity()
    self.assertAlmostEqual(h, -4.3582, 4)
    self.assertAlmostEqual(a, 0.125, 4)
    while paradigm.num_affixes > 1:
      mergers = paradigm.rank_mergers(sort_key="rdiff")
      paradigm = mergers[0]["paradigm"]
    h, a = paradigm.compute_ambiguity()
    self.assertAlmostEqual(h, 0.0, 4)
    self.assertAlmostEqual(a, 1.0, 4)

  def test_semantics_to_inflection(self) -> None:
    paradigm = p.ParadigmInstance([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    self.assertEqual(
      paradigm.semantics_to_inflection["cas=dat,gen=fem,num=sg"],
      "āyai",
    )
    while paradigm.num_affixes > 1:
      mergers = paradigm.rank_mergers(sort_key="rdiff")
      paradigm = mergers[0]["paradigm"]
    self.assertEqual(
      paradigm.semantics_to_inflection["cas=dat,gen=fem,num=sg"],
      "āni",
    )

  def test_inflected_word(self) -> None:
    paradigm = p.InflectedWord([self.cas, self.gen, self.num])
    for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
      paradigm.set_affix_form(f, e)
    paradigm.set_stem_form("sundar")
    forms = paradigm.gen_forms()
    self.assertEqual(forms[0][1], f"sundar{MORPH_BOUNDARY}as")
    self.assertEqual(forms[1][1], f"sundar{MORPH_BOUNDARY}a")
    vms = forms[1][0]
    self.assertEqual(vms, "cas=voc,gen=mas,num=sg")
    signature = paradigm.stem_signature()
    self.assertEqual(signature[1], 0)
    self.assertEqual(paradigm.compute_synonymy(), 0)
    paradigm.set_stem_form("dufus", slots=[vms])
    signature = paradigm.stem_signature()
    self.assertEqual(paradigm.compute_synonymy(), 1)
    self.assertEqual(signature[1], 1)
    forms = paradigm.gen_forms()
    self.assertEqual(forms[1][1], f"dufus{MORPH_BOUNDARY}a")

  def test_volume(self) -> None:
    paradigms = []
    for _ in range(VOLUME.value):
      paradigm = p.InflectedWord([self.cas, self.gen, self.num])
      for f, e in SANSKRIT_ADJECTIVE_ENDINGS:
        paradigm.set_affix_form(f, e)
      paradigm.set_stem_form("sundar")
      paradigms.append(paradigm)
    self.assertEqual(len(paradigms), VOLUME.value)


if __name__ == "__main__":
  absltest.main()
