"""Investigate linguistic differences for different seeds' different results.

The rule checking in apply_rules assumes that we are using the initial lexicon,
which should provide the affixes as they were generated from the underlying
model. We check to make sure there is only one pattern of affixes and warn if
this is not the case, and similarly for stems.

Note the above assumptions will only be valid if the 0th lexicon involves no
phonological rules, assuming these are all introduced in a cascade later.
"""

import collections
import csv
import glob

from absl import app
from absl import flags
from absl import logging
from core.utils import build_merged_config
from core.phonology import phonrules as pr
from core.phonology import rule_library
from core.phonology.phonemes import MORPH_BOUNDARY

from typing import Dict, Sequence, Tuple

YAML = flags.DEFINE_string("yaml", None, "Path to experiment's YAML specs")
INITIAL_LEXICON = flags.DEFINE_string(
  "initial_lexicon",
  None,
  "Path to initiallexicon",
)
FINAL_LEXICONS = flags.DEFINE_string(
  "final_lexicons",
  None,
  "Glob of final lexicons",
)
SHOW_EXAMPLES = flags.DEFINE_bool(
  "show_examples",
  False,
  "Show examples of changes",
)


def load_rules(config: Dict) -> Sequence[pr.RuleSchema]:
  rules = []
  for tick in config["events"]:
    tick_table = config["events"][tick]
    if not tick_table:
      continue
    tick_table = tick_table[0]
    if (
        tick_table["type"] == "cascade" and
        "params" in tick_table and
        "cascade_rules" in tick_table["params"]
    ):
      for rule_name in tick_table["params"]["cascade_rules"]:
        rules.append(rule_name)
  return [pr.RULES[name] for name in rules]


def load_lexicon() -> Sequence[str]:
  entries = []
  affix_sanity = set()
  with open(INITIAL_LEXICON.value) as s:
    reader = csv.reader(s, delimiter="\t")
    for row in reader:
      stem_sanity = set()
      affixes = row[4]
      affix_sanity.add(affixes)
      stem = row[5]
      forms = row[6]
      for form in forms.split():
        base = form.split("+")[0]
        stem_sanity.add(base)
      if len(stem_sanity) > 1:
        logging.warning(
          f"More than one stem for `{base}`: is this an initial lexicon?"
        )
      entries.append((affixes, stem))
  if len(affix_sanity) > 1:
    logging.warning("More than one set of affixes: is this an initial lexicon?")
  return entries


def apply_rules(
    rules: Sequence[pr.RuleSchema],
    entries: Tuple[Sequence[str]],
) -> Dict[str, float]:
  total = collections.defaultdict(int)
  change = collections.defaultdict(int)
  examples = {}
  bound = MORPH_BOUNDARY
  affixes = []
  for affixes, stem in entries:
    forms = [f"{stem}{bound}{a}" for a in affixes.split()]
    for form in forms:
      inp = form
      for rule in rules:
        out = rule.tostring(inp)
        total[rule.name] += 1
        if out != inp:
          change[rule.name] += 1
          if SHOW_EXAMPLES.value:
            examples[rule.name] = { "base": form, "input": inp, "output": out }
        inp = out
      total["ANY RULE"] += 1
      if out != form:
        change["ANY RULE"] += 1
  if SHOW_EXAMPLES.value:
    examples["affixes"] = affixes
  return {
    n : change[n] / total[n] for n in [r.name for r in rules] + ["ANY RULE"]
  }, examples


def stem_and_paradigm_stats() -> Dict[str, float]:
  lexicons = glob.glob(FINAL_LEXICONS.value)
  mean_stem_alt_counts = 0
  mean_paradigm_counts = 0
  num_lexicons = 0
  for lexicon in lexicons:
    with open(lexicon) as s:
      stem_alt_counts = collections.defaultdict(int)
      paradigm_counts = collections.defaultdict(int)
      for line in s:
        line = line.split("\t")
        stem_alt_counts[line[2]] += 1
        paradigm_counts[line[3]] += 1
    mean_stem_alt_counts += len(stem_alt_counts)
    mean_paradigm_counts += len(paradigm_counts)
    num_lexicons += 1
  mean_stem_alt_counts /= num_lexicons
  mean_paradigm_counts /= num_lexicons
  stats = {
      "mean_stem_alt_counts": mean_stem_alt_counts,
      "mean_paradigm_counts": mean_paradigm_counts,
    }
  return stats


def print_stats(
    seed: int,
    rule_stats: Dict[str, float],
    examples: Dict[str, str],
    final_lexicon_stats: Dict[str, float],
) -> None:
  print("*" * 40)
  print(f"Seed: {seed}")
  print(f"Mean # stem alt: {final_lexicon_stats['mean_stem_alt_counts']}")
  print(f"Mean # paradigm: {final_lexicon_stats['mean_paradigm_counts']}")
  total = 0
  for name in rule_stats:
    if name == "ANY RULE":
      continue
    stats = rule_stats[name]
    print(f"{name:25s}\t{stats:0.4f}")
  rule = "ANY RULE"
  total = rule_stats[rule]
  print(f"{rule:25s}\t{total:0.4f}")
  if examples:
    print("-" * 40)
    print("EXAMPLES:")
    print(f"Affixes:\t{examples['affixes']}")
    print(f"{'RULE':25s}:\tBASE FORM\tINPUT -> OUTPUT")
    for name in rule_stats:
      if name not in examples:
        continue
      bas = examples[name]["base"]
      inp = examples[name]["input"]
      out = examples[name]["output"]
      print(f"{name:25s}:\tbase={bas}\t{inp} -> {out}")


def main(unused_argv):
  config = build_merged_config(YAML.value)
  seed = config["seed"]
  rules = load_rules(config)
  entries = load_lexicon()
  rule_stats, examples = apply_rules(rules, entries)
  final_lexicon_stats = stem_and_paradigm_stats()
  print_stats(seed, rule_stats, examples, final_lexicon_stats)


if __name__ == "__main__":
  flags.mark_flag_as_required("yaml")
  flags.mark_flag_as_required("initial_lexicon")
  flags.mark_flag_as_required("final_lexicons")
  app.run(main)
