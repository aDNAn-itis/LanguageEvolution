"""Generates statistics on feeding possibilities for rule pairs.
"""

import core.lexicon.templates as templ
import core.phonology.phonrules as phonrules
import core.phonology.rule_library
import sys

from absl import app
from absl import flags
from absl import logging
from core.phonology.phonemes import MORPH_BOUNDARY
from numpy import random
from typing import Sequence, TextIO


NUM_BASE_FORMS = flags.DEFINE_integer(
  "num_base_forms",
  1000,
  "Number of base forms to generate",
)
NUM_AFFIXES = flags.DEFINE_integer(
  "num_affixes",
  6,
  "Number of affixes to generate",
)
DEPTH = flags.DEFINE_integer(
  "depth",
  6,
  "How many rules to allow in a cascade",
)
SEED = flags.DEFINE_integer(
  "seed",
  42,
  "Random seed",
)
TEMPLATE = flags.DEFINE_string(
  "template",
  "S_CVCCVCj",
  "Template from core.lexicon.templates to use",
)
AFFIX_TEMPLATE = flags.DEFINE_string(
  "affix_template",
  "S_VC",
  "Affix template from core.lexicon.templates to use",
)
OUTFILE = flags.DEFINE_string(
  "outfile",
  None,
  "Output file",
)


_CACHE = {}


def gen_stem_forms() -> Sequence[str]:
  forms = templ.template_to_list(TEMPLATE.value)
  random.shuffle(forms)
  return forms[:NUM_BASE_FORMS.value]


def gen_affix_forms() -> Sequence[str]:
  forms = templ.template_to_list(AFFIX_TEMPLATE.value)
  random.shuffle(forms)
  return forms[:NUM_AFFIXES.value]


def test_rules(
    forms: Sequence[str],
    original_forms: Sequence[str],
    rules: Sequence[str],
    used_rules: Sequence[str] = [],
    stream: TextIO=None,
    depth: int=0,
) -> None:

  def print_result(forms, original_forms, rules, used_rules, stream):
    rule_seq = ",".join(used_rules)
    diffs = 0
    for f, o in zip(forms, original_forms):
      if f == o:
        continue
      diffs += 1
    prop = diffs / (NUM_BASE_FORMS.value * NUM_AFFIXES.value)
    stat = f"{rule_seq}:\t{prop}"
    stream.write(f"{stat}\n")

  def run_rule(form, rule):
    if (form, rule) not in _CACHE:
      _CACHE[form, rule] = phonrules.RULES[rule].tostring(form)
    return _CACHE[form, rule]

  if depth == 0 or not rules:
    print_result(forms, original_forms, rules, used_rules, stream)
    return
  for rule in rules:
    diffs = 0
    outputs = []
    for form in forms:
      output = run_rule(form, rule)
      outputs.append(output)
      if output == form:
        continue
      diffs += 1
    if diffs == 0:
      if used_rules:
        print_result(forms, original_forms, rules, used_rules, stream)
      continue
    idx = rules.index(rule)
    new_rules = rules[:idx] + rules[idx + 1:]
    test_rules(
      forms=outputs,
      original_forms=forms,
      rules=new_rules,
      used_rules=used_rules + [rule],
      stream=stream,
      depth=depth-1,
    )


def main(unused_argv):
  random.seed(SEED.value)
  stem_forms = gen_stem_forms()
  affixes = gen_affix_forms()
  forms = []
  for f in stem_forms:
    for a in affixes:
      forms.append(f"{f}{MORPH_BOUNDARY}{a}")
  msg = forms[:NUM_AFFIXES.value * 2]
  msg = ", ".join(msg)
  logging.info(msg)
  all_rules = [r for r in phonrules.RULES if r != "DelMorph"]
  msg = f"Choosing cascades of {DEPTH.value} of {len(all_rules)} rules."
  logging.info(msg)
  s = sys.stdout
  if OUTFILE.value:
    s = open(OUTFILE.value, "w")
  test_rules(
    forms=forms,
    original_forms=forms,
    rules=all_rules,
    stream=s,
    depth=DEPTH.value,
  )


if __name__ == "__main__":
  app.run(main)
