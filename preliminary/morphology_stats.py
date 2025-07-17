"""Computes various statistics for a run of the model.

1. Counts of stem alternate patterns.
2. Counts of paradigms.
3. Counts of multiple stem forms.
4. Statistics of how many forms are derivable using the original
   phonological rules.
"""

import csv
import os
import phonrules
import re

import morphology as morph
import rule_library as rl

from absl import flags
from absl import app
from collections import defaultdict
from glob import glob


EXPERIMENT = flags.DEFINE_string(
  "experiment",
  None,
  "Base directory for experiment",
)
RULES = flags.DEFINE_list(
  "rules",
  [],
  "List of rules that are named in rule_library.py.\n"
  "Current set is:\n"
  "AccentShift, Deaccent, IambicReversal, ReduceVowel, FullReduceVowel\n"
  "ReduceVowelAfterNonAccent, FullReduceVowelAfterNonAccent\n"
  "DelSchwa, VoicingAssimilation, NasalAssimilation, Fronting\n"
  "Apocope, Fortition, VowelAssimilation, VowelDeletion.",
)


def compute_lexical_stats(lexicon_path, cascade):
  signature_stats = defaultdict(int)
  paradigm_stats = defaultdict(int)
  total_forms = 0
  total_predictable_forms = 0
  number_of_borrowings = 0
  number_of_stem_changes = 0
  with open(lexicon_path) as s:
    reader = csv.reader(s, delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
      number_of_borrowings += int(bool(int(row[0])))
      number_of_stem_changes += 1 if row[1] == "True" else 0
      signature_stats[row[2]] += 1
      affixes = row[4]
      paradigm_stats[row[3], affixes] += 1
      affixes = [a.strip() for a in affixes.split(",")]
      stem = row[5]
      word_forms = morph.WordForms(
        stem=stem,
        affixes=affixes,
        stem_prob=0.0,
        affix_probs=[1.0] * len(affixes),
        cascade=cascade,
      )
      forms = row[6].split()
      for idx, form in enumerate(forms):
        word_forms.set_form(idx, form)
      total_predictable_forms += sum(word_forms.predictable_forms())
      total_forms += len(forms)
  return {
    "paradigm_stats": paradigm_stats,
    "signature_stats": signature_stats,
    "paradigm_counts": len(paradigm_stats),
    "signature_counts": len(signature_stats),
    "predictable_forms": total_predictable_forms / total_forms,
    "number_of_borrowings": number_of_borrowings,
    "number_of_stem_changes": number_of_stem_changes,
  }


def parse_lexicon_name(path):
  parsed = re.match(r".*agent_(\d)_(\d\d)_lexicon", path)
  if not parsed:
    return parsed
  return int(parsed.group(1)),  int(parsed.group(2))


def main(unused_argv):
  cascade = None
  rules = [phonrules.RULES[r] for r in RULES.value]
  if rules:
    cascade = phonrules.Cascade(*rules)
  pattern = os.path.join(EXPERIMENT.value, "agent_?_??_lexicon.txt")
  paths = sorted(glob(pattern))
  experiments = defaultdict(lambda: defaultdict(dict))
  for path in paths:
    run, agent = parse_lexicon_name(path)
    experiments[run][agent] = compute_lexical_stats(path, cascade)
    pcount = experiments[run][agent]["paradigm_counts"]
    scount = experiments[run][agent]["signature_counts"]
    pforms = experiments[run][agent]["predictable_forms"]
    nborrowings = experiments[run][agent]["number_of_borrowings"]
    nstemchanges = experiments[run][agent]["number_of_stem_changes"]
    print(
      f"{run}\t{agent}\t{scount}\t{pcount}\t"
      f"{pforms:0.3f}\t{nborrowings}\t{nstemchanges}"
    )


if __name__ == "__main__":
  flags.mark_flag_as_required("experiment")
  app.run(main)
