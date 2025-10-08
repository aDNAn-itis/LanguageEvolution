"""Test for form classifier."""

import core.forms.form_classifier as fc

from absl import logging
from absl.testing import absltest


class FormClassifierTester(absltest.TestCase):

  def test_matches(self) -> None:
    matches = fc.classify_form("g'ab\"op")
    self.assertTrue(matches["CONSONANT_FINAL"])
    self.assertFalse(matches["VOWEL_FINAL"])
    self.assertTrue(matches["TROCHAIC"])
    self.assertTrue(matches["S_CVCVC"])
    self.assertTrue(matches["S_CVCCVC"])
    matches = fc.classify_form("g\"ab'o")
    self.assertTrue(matches["VOWEL_FINAL"])
    self.assertFalse(matches["CONSONANT_FINAL"])
    self.assertTrue(matches["IAMBIC"])
    self.assertTrue(matches["S_CVCVC"])
    self.assertTrue(matches["S_CVCCVC"])
    matches = fc.classify_form("g\"abb'o")
    self.assertTrue(matches["S_CVCCVC"])
    self.assertFalse(matches["S_CVCVC"])


if __name__ == "__main__":
  absltest.main()
