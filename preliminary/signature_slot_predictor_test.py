# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Test for language utilities."""

import os
import random

import lexicon as lex
import signature_slot_predictor as sig

from absl import app
from absl import flags
from absl import logging
from absl.testing import absltest
from base import BASE
from copy import deepcopy
from typing import Sequence


PLOT = flags.DEFINE_integer("plot", -1, "Which tree to plot, if any")
TEST_DATA = flags.DEFINE_string(
  "test_data",
  f"{BASE}/testdata",
  "Path to test data directory.",
)


TRAINING = [
  (0, 0, 1, 0),
  (0, 0, 1, 1),
  (0, 2, 1, 1),
  (0, 0, 1, 0),
  (0, 0, 1, 1),
  (0, 2, 1, 1),
  (0, 2, 1, 1),
  (0, 2, 1, 1),
  (0, 2, 1, 1),
  (0, 2, 1, 1),
  (0, 2, 1, 1),
  (0, 0, -1, 0),
  (0, 0, 1, -1),
  (0, -1, 1, 1),
]

EVAL = [
  (0, 0, -1, 0),
  (0, 0, 1, 0),
  (0, 0, 1, -1),
  (0, -1, 1, 1),
  (-1, -1, -1, -1),
  (-1, -1, -1, 0),
  (0, -1, -1, -1),
]

RESULTS = [
  (0, 0, 1, 0),
  (0, 0, 1, 0),
  (0, 0, 1, 0),
  (0, 2, 1, 1),
  (0, 0, 1, 1),
  (0, 0, 1, 0),
  (0, 0, 1, 1),
]


class SignatureSlotPredictorTest(absltest.TestCase):

  def test_signature_slot_predictor(self) -> None:
    """Tester for Classifier."""
    classifier = sig.Classifier(training_signatures=TRAINING)
    for e, r in zip(EVAL, RESULTS):
      self.assertEqual(classifier.fill(e), r)
    if PLOT.value > -1:
      classifier.plot(PLOT.value)

  def test_large_signature_set(self) -> None:
    with open(os.path.join(TEST_DATA.value, "sigs.txt")) as s:
      training = [eval(line.strip()) for line in s.readlines()]
      classifier = sig.Classifier(training_signatures=training)
      e = (-1, -1, -1, -1, -1, -1, -1, -1)
      self.assertEqual(classifier.fill(e), (0, 1, 2, 1, 2, 0, 0, 0))
      e = (0, 1, 2, 3, -1, 0, 0, 0)
      self.assertEqual(classifier.fill(e), (0, 1, 2, 3, 1, 0, 0, 0))
      e = (0, 1, 2, -1, 1, 0, 0, 0)
      self.assertEqual(classifier.fill(e), (0, 1, 2, 3, 1, 0, 0, 0))
    if PLOT.value > -1:
      classifier.plot(PLOT.value)

  def test_large_signature_set_sequential(self) -> None:
    with open(os.path.join(TEST_DATA.value, "sigs.txt")) as s:
      training = [eval(line.strip()) for line in s.readlines()]
      classifier = sig.Classifier(training_signatures=training)
      e = (-1, -1, -1, -1, -1, -1, -1, -1)
      self.assertEqual(classifier.fill(e, True), (0, 1, 2, 1, 2, 0, 0, 0))
      e = (0, 1, 2, 3, -1, 0, 0, 0)
      self.assertEqual(classifier.fill(e, True), (0, 1, 2, 3, 1, 0, 0, 0))
      e = (0, 1, 2, -1, 1, 0, 0, 0)
      self.assertEqual(classifier.fill(e, True), (0, 1, 2, 3, 1, 0, 0, 0))

  def test_large_signature_set_use_num_slots(self) -> None:
    with open(os.path.join(TEST_DATA.value, "sigs.txt")) as s:
      training = [eval(line.strip()) for line in s.readlines()]
      classifier = sig.Classifier(
        training_signatures=training,
        use_num_slots=True,
        criterion="log_loss",
      )
      e = (-1, -1, 1, -1, -1, -1, -1, -1)
      self.assertEqual(classifier.fill(e), (0, 1, 1, 1, 1, 0, 0, 0))
      e = (0, 1, 2, 3, -1, 0, 0, 0)
      self.assertEqual(classifier.fill(e), (0, 1, 2, 3, 1, 0, 0, 0))
      e = (0, 1, 2, -1, 1, 0, 0, 0)
      self.assertEqual(classifier.fill(e), (0, 1, 2, 1, 1, 0, 0, 0))
      e = (0, 1, -1, -1, -1, 0, 0, 0)
      self.assertEqual(classifier.fill(e), (0, 1, 1, 1, 1, 0, 0, 0))
    if PLOT.value > -1:
      classifier.plot(PLOT.value)


if __name__ == "__main__":
  absltest.main()
