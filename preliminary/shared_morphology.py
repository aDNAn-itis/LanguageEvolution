"""Extract details on shared morphology.
"""

import csv
import os
import re

from absl import flags
from absl import app
from collections import defaultdict
from glob import glob


EXPERIMENT = flags.DEFINE_string(
  "experiment",
  None,
  "Base directory for experiment",
)


def extract_morphology(lexicon_path):
  all_entries = []
  with open(lexicon_path) as s:
    reader = csv.reader(s, delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
      stem_changes = row[1]
      signature = row[2]
      affixes = row[4]
      stem = row[5]
      forms = row[6]
      all_entries.append(
        {
          "stem_changes": stem_changes,
          "signature": signature,
          "affixes": affixes,
          "stem": stem,
          "forms": forms,
        }
      )
  return all_entries


def last_lexicons(paths):
  paths = sorted(paths)
  final_paths = {}
  for path in paths:
    m = re.search(r"agent_(\d+)_", path)
    agent = m.group(1)
    final_paths[agent] = path
  return sorted([v for v in final_paths.values()])


def main(unused_argv):
  pattern = os.path.join(EXPERIMENT.value, "agent_?_??_lexicon.txt")
  paths = last_lexicons(glob(pattern))
  morphologies = []
  for path in paths:
    morphologies.append(extract_morphology(path))
  for i in range(len(morphologies[0])):
    variants_to_agent = defaultdict(list)
    for k, entries in enumerate(morphologies):
      stem_changes = entries[i]["stem_changes"]
      signature = entries[i]["signature"]
      affixes = entries[i]["affixes"]
      stem = entries[i]["stem"]
      forms = entries[i]["forms"]
      #line = f"{signature}\t{affixes}\t{stem}\t{forms}"
      line = f"{stem_changes}\t{signature}\t{affixes}\t{forms}"
      variants_to_agent[line].append(k)
    print("*" * 80)
    for line in variants_to_agent:
      prefix = ",".join([str(k) for k in variants_to_agent[line]])
      print(f"{prefix}\t{line}")


if __name__ == "__main__":
  flags.mark_flag_as_required("experiment")
  app.run(main)
