# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Test for synonyms library."""

import synonyms as lib

from absl.testing import absltest
from absl import flags
from absl import logging
from base import BASE
from PIL import Image


GEN_DATA = flags.DEFINE_bool("gen_data", False, "Generate data.")
TEST_IMAGE = flags.DEFINE_string(
  "test_image",
  f"{BASE}/testdata/test_image.png",
  "Test image.",
)
TEST_IMAGE2 = flags.DEFINE_string(
  "test_image2",
  f"{BASE}/testdata/test_image2.png",
  "Test image 2.",
)
TEST_IMAGE3 = flags.DEFINE_string(
  "test_image3",
  f"{BASE}/testdata/test_image3.png",
  "Test image 3.",
)
TEST_IMAGE3_SUMMARY = flags.DEFINE_string(
  "test_image3_summary",
  f"{BASE}/testdata/test_image3_summary.png",
  "Test image 3 summary image.",
)
SHOW_IMAGES = flags.DEFINE_bool("show_images", False, "Show images.")


PATTERN_1 = [
  ("parl", "o"),
  ("parl", "i"),
  ("parl", "a"),
  ("parl", "iamo"),
  ("parl", "ite"),
  ("parl", "ono"),
  #
  ("parl", "a"),
  ("parl", "a"),
  ("parl", "a"),
  ("parl", "iamo"),
  ("parl", "iate"),
  ("parl", "ano"),
]

# TODO(rws): Pattern 2 is "saved" by having a predictable stress-based
# alternation. We will need to allow such escape clauses to influence the
# fitness measure.
PATTERN_2 = [
  ("od", "o"),
  ("od", "i"),
  ("od", "e"),
  ("ud", "iamo"),
  ("ud", "ite"),
  ("od", "ono"),
  #
  ("od", "a"),
  ("od", "a"),
  ("od", "a"),
  ("ud", "iamo"),
  ("ud", "iate"),
  ("od", "ano"),
]

PATTERN_2_FORMS = "od/od/od/ud/ud/od/od/od/od/ud/ud/od"

PATTERN_3 = [
  ("salg", "o"),
  ("sal", "i"),
  ("sal", "e"),
  ("sal", "iamo"),
  ("sal", "ite"),
  ("salg", "ono"),
  #
  ("salg", "a"),
  ("salg", "a"),
  ("salg", "a"),
  ("sal", "iamo"),
  ("sal", "iate"),
  ("salg", "ano"),
]

PATTERN_3_FORMS = "salg/sal/sal/sal/sal/salg/salg/salg/salg/sal/sal/salg"

PATTERN_3a = [
  ("zalg", "o"),
  ("zal", "i"),
  ("zal", "e"),
  ("zal", "iamo"),
  ("zal", "ite"),
  ("zalg", "ono"),
  #
  ("zalg", "a"),
  ("zalg", "a"),
  ("zalg", "a"),
  ("zal", "iamo"),
  ("zal", "iate"),
  ("zal", "ano"),
]

PATTERN_3a_FORMS = "zalg/zal/zal/zal/zal/zalg/zalg/zalg/zalg/zal/zal/zal"

PATTERN_3a_REPLACEMENT = [
  ("zalg", "o"),
  ("zal", "i"),
  ("zal", "e"),
  ("zal", "iamo"),
  ("zal", "ite"),
  ("zalg", "ono"),
  #
  ("zalg", "a"),
  ("zalg", "a"),
  ("zalg", "a"),
  ("zal", "iamo"),
  ("zal", "iate"),
  ("zalg", "ano"),
]

PATTERN_3b = [
  ("jalg", "o"),
  ("jal", "i"),
  ("jal", "e"),
  ("jal", "iamo"),
  ("jal", "ite"),
  ("jalg", "ono"),
  #
  ("jal", "a"),
  ("jal", "a"),
  ("jal", "a"),
  ("jal", "iamo"),
  ("jal", "iate"),
  ("jalg", "ano"),
]

PATTERN_3b_FORMS = "jalg/jal/jal/jal/jal/jalg/jal/jal/jal/jal/jal/jalg"

PATTERN_3b_REPLACEMENT = [
  ("jalg", "o"),
  ("jal", "i"),
  ("jal", "e"),
  ("jal", "iamo"),
  ("jal", "ite"),
  ("jalg", "ono"),
  #
  ("jalg", "a"),
  ("jalg", "a"),
  ("jalg", "a"),
  ("jal", "iamo"),
  ("jal", "iate"),
  ("jalg", "ano"),
]

PATTERN_4 = [
  ("muoi", "o"),
  ("muor", "i"),
  ("muor", "e"),
  ("mor", "iamo"),
  ("mor", "ite"),
  ("muoi", "ono"),
  #
  ("muoi", "a"),
  ("muoi", "a"),
  ("muoi", "a"),
  ("mor", "iamo"),
  ("mor", "iate"),
  ("muoi", "ano"),
]

class TestSynonyms(absltest.TestCase):

  def test_signature_to_form_distribution(self):
    fd = lib.signature_to_form_distribution(
      (0, 1, 1, 2, 2, 0, 0, 0, 0, 2, 2, 0),
    )
    self.assertEqual(fd, [{0, 5, 6, 7, 8, 11}, {1, 2}, {9, 10, 3, 4}])

  def test_synonym_sets(self):
    patt1 = lib.create_synonym_set(PATTERN_1, height=20, border=True)
    self.assertEqual(patt1.signature, (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    self.assertEqual(patt1.cost, 0)
    patt2 = lib.create_synonym_set(PATTERN_2, height=20, border=True)
    self.assertEqual(patt2.signature, (0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0))
    self.assertEqual(patt2.cost, 1)
    patt3 = lib.create_synonym_set(PATTERN_3, height=20, border=True)
    self.assertEqual(patt3.signature, (0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0))
    patt3a = lib.create_synonym_set(PATTERN_3a, height=20, border=True)
    self.assertEqual(patt3a.signature, (0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1))
    patt3b = lib.create_synonym_set(PATTERN_3b, height=20, border=True)
    self.assertEqual(patt3b.signature, (0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0))
    self.assertEqual(patt3.cost, 1)
    patt4 = lib.create_synonym_set(PATTERN_4, height=20, border=True)
    self.assertEqual(patt4.signature, (0, 1, 1, 2, 2, 0, 0, 0, 0, 2, 2, 0))
    self.assertEqual(patt4.cost, 2)
    test_img = patt1.stack_image(*[patt2, patt3, patt3a, patt3b, patt4])
    self.assertEqual(patt3.forms_as_string, PATTERN_3_FORMS)
    self.assertEqual(patt3a.forms_as_string, PATTERN_3a_FORMS)
    self.assertEqual(patt3b.forms_as_string, PATTERN_3b_FORMS)
    self.assertNotEqual(patt3b, patt3a)
    self.assertEqual(
      patt3,
      lib.create_synonym_set(PATTERN_3b_REPLACEMENT, height=20, border=True),
    )
    if not GEN_DATA.value:  # Don't run this test if we are generating.
      golden_img = Image.open(TEST_IMAGE.value)
      self.assertEqual(golden_img.tobytes(), test_img.tobytes())

  def test_synonym_transfer(self):
    this = lib.create_synonym_set(PATTERN_4, height=20, border=True)
    other = lib.create_synonym_set(PATTERN_3b, height=20, border=True)
    self.assertNotEqual(this.form_distribution, other.form_distribution)
    this.transfer_from_other(other)
    self.assertEqual(this.form_distribution, other.form_distribution)
    self.assertEqual(
      this.forms_as_string,
      "muoi/muor/muor/muor/muor/muoi/muor/muor/muor/muor/muor/muoi",
    )

  def test_synonym_system(self):
    sets = [
      lib.create_synonym_set(PATTERN_1, height=20, border=True),
      lib.create_synonym_set(PATTERN_2, height=20, border=True),
      lib.create_synonym_set(PATTERN_3, height=20, border=True),
      lib.create_synonym_set(PATTERN_3a, height=20, border=True),
      lib.create_synonym_set(PATTERN_3b, height=20, border=True),
      lib.create_synonym_set(PATTERN_4, height=20, border=True),
    ]
    system = lib.SynonymSystem(*sets)
    self.assertEqual(system.variation_cost, 6)
    self.assertEqual(system.individual_cost, 6)
    self.assertAlmostEqual(system.weighted_individual_cost, 5.0, 2)
    self.assertAlmostEqual(system.weighted_variation_cost, 3.0, 2)
    self.assertEqual(system.num_systems, 6)

    system_with_weights = lib.SynonymSystem(
      *sets,
      target_probabilities=[0.5, 0.1, 0.1, 0.1, 0.05, 0.5],
    )
    self.assertAlmostEqual(
      system_with_weights.weighted_individual_cost,
      4.65,
      2,
    )
    self.assertAlmostEqual(
      system_with_weights.weighted_variation_cost,
      3.60,
      2,
    )

    def image(system, image_path, summary=False):
      if summary:
        test_img = system.summary_image()
      else:
        test_img = system.image()
      if GEN_DATA.value:
        test_img.save(image_path)
      golden_img = Image.open(image_path)
      self.assertEqual(golden_img.tobytes(), test_img.tobytes())
      if SHOW_IMAGES.value:
        test_img.show()

    image(system, TEST_IMAGE.value)

    # Also check copy is working
    system_copy = system.copy()

    self.assertTrue(
      system_copy.replace(
        PATTERN_3a_FORMS,
        lib.create_synonym_set(PATTERN_3a_REPLACEMENT, height=20, border=True),
      )
    )
    self.assertEqual(system_copy.variation_cost, 5)
    self.assertEqual(system_copy.individual_cost, 6)
    image(system_copy, TEST_IMAGE2.value)

    self.assertTrue(
      system_copy.replace(
        PATTERN_3b_FORMS,
        lib.create_synonym_set(PATTERN_3b_REPLACEMENT, height=20, border=True),
      )
    )
    self.assertEqual(system_copy.variation_cost, 4)
    self.assertAlmostEqual(system_copy.weighted_variation_cost, 2.33, 2)
    self.assertEqual(system_copy.individual_cost, 6)
    image(system_copy, TEST_IMAGE3.value)
    image(system_copy, TEST_IMAGE3_SUMMARY.value, summary=True)

    # This should not have changed:
    self.assertEqual(system.variation_cost, 6)
    self.assertEqual(system.individual_cost, 6)
    self.assertAlmostEqual(system_copy.weighted_variation_cost, 2.33, 2)
    worst = system.worst()
    self.assertEqual(
      worst,
      (
        2,
        4,
        {
          (0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0),
          (0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0),
          (0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1),
          (0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0),
        }
      )
    )
    worst_sets = system.find_synonym_sets_with_signatures(worst[2])
    self.assertEqual(worst_sets[0].forms_as_string, PATTERN_2_FORMS)
    logging.info(worst_sets[-1])
    logging.info(worst_sets[-1].form_distribution)
    new_set = lib.SynonymSet(
      worst_sets[-1].forms,
      worst_sets[1].form_distribution,
      worst_sets[-1].num_slots,
      worst_sets[-1].height,
      worst_sets[-1].border,
    )
    logging.info(new_set)
    logging.info(worst_sets[1].form_distribution)
    logging.info(new_set.form_distribution)
    self.assertEqual(
      new_set.forms_as_string,
      "jalg/jal/jal/jal/jal/jalg/jalg/jalg/jalg/jal/jal/jalg",
    )

  def test_update_synonym_system(self):
    sets = [
      lib.create_synonym_set(PATTERN_1, height=20, border=True),
      lib.create_synonym_set(PATTERN_2, height=20, border=True),
      lib.create_synonym_set(PATTERN_3, height=20, border=True),
      lib.create_synonym_set(PATTERN_3a, height=20, border=True),
      lib.create_synonym_set(PATTERN_3b, height=20, border=True),
      lib.create_synonym_set(PATTERN_4, height=20, border=True),
    ]
    system_with_weights = lib.SynonymSystem(
      *sets,
      target_probabilities=[0.5, 0.1, 0.1, 0.1, 0.05, 0.5],
    )
    self.assertAlmostEqual(
      system_with_weights.weighted_variation_cost,
      3.60,
      2,
    )
    new_system_with_weights = system_with_weights.update_system(
      (0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1),
      (0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0),
    )
    self.assertAlmostEqual(
      new_system_with_weights.weighted_variation_cost,
      2.95,
      2,
    )

  def test_all_possible_updates(self):
    sets = [
      lib.create_synonym_set(PATTERN_1, height=20, border=True),
      lib.create_synonym_set(PATTERN_2, height=20, border=True),
      lib.create_synonym_set(PATTERN_3, height=20, border=True),
      lib.create_synonym_set(PATTERN_3a, height=20, border=True),
      lib.create_synonym_set(PATTERN_3b, height=20, border=True),
      lib.create_synonym_set(PATTERN_4, height=20, border=True),
    ]
    system_with_weights = lib.SynonymSystem(
      *sets,
      target_probabilities=[0.5, 0.1, 0.1, 0.1, 0.05, 0.5],
    )
    updates = system_with_weights.all_possible_updates()
    self.assertAlmostEqual(updates[0].cost_reduction, 0.693, 2)


if __name__ == "__main__":
  absltest.main()
