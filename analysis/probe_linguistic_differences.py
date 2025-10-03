"""Investigate linguistic differences for different seeds' different results."""

import collections
import csv

from absl import app
from absl import flags
from core.utils import build_merged_config
from core.phonology import phonrules as pr
from core.phonology import rule_library

from typing import Dict, Sequence, Tuple

YAML = flags.DEFINE_string("yaml", None, "Path to experiment's YAML specs")
LEXICON = flags.DEFINE_string("lexicon", None, "Path to lexicon")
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
  with open(LEXICON.value) as s:
    reader = csv.reader(s, delimiter="\t")
    for row in reader:
      affixes = row[4]
      stem = row[5]
      forms = row[6]
      entries.append((affixes, stem, forms))
  return entries


def apply_rules(
    rules: Sequence[pr.RuleSchema],
    entries: Tuple[Sequence[str]],
) -> Dict[str, float]:
  total = collections.defaultdict(int)
  change = collections.defaultdict(int)
  examples = {}
  for _, _, forms in entries:
    for form in forms.split():
      inp = form
      for rule in rules:
        out = rule.tostring(inp)
        total[rule.name] += 1
        if inp != out:
          change[rule.name] += 1
          if SHOW_EXAMPLES.value:
            examples[rule.name] = { "base": form, "input": inp, "output": out }
        inp = out
  return {n : change[n] / total[n] for n in [r.name for r in rules]}, examples


def print_stats(
    seed: int,
    rule_stats: Dict[str, float],
    examples: Dict[str, str],
) -> None:
  print("*" * 40)
  print(f"Seed: {seed}")
  total = 0
  for name in rule_stats:
    stats = rule_stats[name]
    total += stats
    if stats == 0:
      continue
    print(f"{name:25s}\t{stats:0.4f}")
  print(f"{'TOTAL':25s}\t{total:0.4f}")
  if examples:
    print("-" * 40)
    print("EXAMPLES:")
    print(f"{'RULE':25s}:\tBASE FORM\tINPUT -> OUTPUT")
    for name in examples:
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
  print_stats(seed, rule_stats, examples)


if __name__ == "__main__":
  flags.mark_flag_as_required("yaml")
  flags.mark_flag_as_required("lexicon")
  app.run(main)
