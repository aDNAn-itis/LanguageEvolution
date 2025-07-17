# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Runs a simulation of stem alternations."""

import collections
import os
import re

import lexicon as lex
import matplotlib.pyplot as plt
import morphology as morph
import phonrules
import rule_library as lib

import pynini as py

from absl import app
from absl import flags
from absl import logging
from base import BASE

from typing import Sequence


_RULES = [
  "Deaccent",
  "IambicReversal",
  "ReduceVowelAfterNonAccent",
  "VoicingAssimilation",
  "NasalAssimilation",
]

VERBOSE = flags.DEFINE_bool("verbose", False, "Verbose mode")
NUM_EXPERIMENTS = flags.DEFINE_integer(
  "num_experiments",
  100,
  "Number of experiments",
)
NUM_STEMS = flags.DEFINE_integer("num_stems", 100, "Number of stems")
NUM_AFFIXES = flags.DEFINE_integer("num_affixes", 10, "Number of affixes")
NUM_TRIALS = flags.DEFINE_integer(
  "num_trials",
  1_000,
  "Number of trials for text generation",
)
PROBABILITY = flags.DEFINE_float(
  "probability",
  0.99,
  "Minimum probability for text generation",
)
RULES = flags.DEFINE_list("rules", _RULES, "List of rules to use")
SHOWPLOT = flags.DEFINE_bool("showplot", True, "Show the plot")
FIGURE = flags.DEFINE_string(
  "figure",
  os.path.join(BASE, "Plots/Figure.png"),
  "Output file for figure",
)


def run_stem_alternates(rules: Sequence[phonrules.Rule]) -> None:
  stems = lex.Lexicon(lex.S_CVCVC)
  affixes = lex.Lexicon(lex.S_CVC)
  cascade = phonrules.Cascade(*rules)
  stats = collections.defaultdict(int)
  for i in range(NUM_EXPERIMENTS.value):
    stem_list = stems.random(NUM_STEMS.value)
    affix_list = affixes.random(NUM_AFFIXES.value)
    slot_frequencies = lex.gen_relative_frequencies(affix_list)
    # Since the ordering of the generated affixes is not important,
    # make the ordering of the slot frequencies consistently from
    # greater to lesser
    slot_frequencies.sort(reverse=True)
    morphology = morph.Morphology(
      stem_list=stem_list,
      affix_list=affix_list,
      cascade=cascade,
      slot_frequencies=slot_frequencies,
    )
    patterns = morphology.stem_alternate_pattern_stats()
    run = f"Run {i}"
    if VERBOSE.value:
      print("*" * 80)
      print(run)
      print("Slot frequencies:\t" +
            " ".join([f"{f:.4f}" for f in morphology.slot_probabilities]))
      for pattern in patterns:
        msg = f"{pattern}\t{len(patterns[pattern])}\t{patterns[pattern][0]}"
        print(msg)
      principal_parts, referrals = morphology.compute_stem_referrals()
      principal_parts_str = ", ".join([str(p) for p in principal_parts])
      print(f"Principal parts:\t{principal_parts_str}")
      print(f"Referrals:\t{referrals}")
      k_trials = morphology.estimate_corpus_for_coverage(
        principal_parts,
        prob=PROBABILITY.value,
      )
      print(
        "Number of trials to see all principal parts:\t"
        f"{k_trials} (probability={PROBABILITY.value})"
      )
    else:
      logging.info(run)
    stats[len(patterns)] += 1
  pattern_counts = list(stats.items())
  pattern_counts.sort()
  num_patterns = [c[0] for c in pattern_counts]
  num_trials = [c[1] for c in pattern_counts]

  def make_plot(num_patterns, num_trials, pattern_counts):
    plt.bar(num_patterns, num_trials)
    plt.title("Distribution of # of stem-variant classes, "
              f"{NUM_EXPERIMENTS.value} trials")
    plt.xlabel("# of stem variants")
    plt.ylabel("Count")
    for index, value in pattern_counts:
      plt.text(index, value, str(value))

  if SHOWPLOT.value:
    make_plot(num_patterns, num_trials, pattern_counts)
    plt.show()
  make_plot(num_patterns, num_trials, pattern_counts)
  plt.savefig(FIGURE.value)


def main(unused_argv):

  def eval_if_safe(name):
    assert re.match("^[A-Za-z_\.]+$", name), f"{name} is an invalid rule name"
    return eval(name)

  # rules = [eval_if_safe(f"lib.{r}") for r in RULES.value]
  rules = [lib.RULES[r] for r in RULES.value]
  if VERBOSE.value:
    print("Rules:\t", " ".join(RULES.value))
  run_stem_alternates(rules)


if __name__ == "__main__":
  app.run(main)
