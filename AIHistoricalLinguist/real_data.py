import sys
import os

sys.path.append(os.path.abspath("analysis"))

import csv
import AIHistoricalLinguist.get_examples as ge
import random

from absl import app
from absl import flags
from collections import defaultdict
from typing import Dict, Sequence, Tuple, Union


LEXICON = flags.DEFINE_string(
  "lexicon",
  None,
  "Path to TSV file with lexicon with real examples.",
)
NUM_SLOTS = flags.DEFINE_integer(
  "num_slots",
  -1,
  "Use first n slots for each set of forms",
)


Entries = Sequence[Dict[str, Union[str, Sequence[str]]]]


def load_data(path: str) -> Entries:
  with open(path) as s:
    reader = csv.reader(s, delimiter="\t", quotechar='"')
    rows = [r for r in reader]
    hdr = rows[0]
    body = rows[1:]
    indices = {h: hdr.index(h) for h in hdr}
    entries = []
    for entry in body:
      signature = tuple([f"{i}" for i in eval(entry[indices["signature"]])])
      stems = eval(entry[indices["stems"]])
      affixes = eval(entry[indices["removed_exponents"]])
      affixes = [a if a else "" for a in affixes ]
      num_slots = len(affixes)
      if NUM_SLOTS.value > 0:
        signature = signature[:NUM_SLOTS.value]
        stems = stems[:NUM_SLOTS.value]
        affixes = affixes[:NUM_SLOTS.value]
        num_slots = NUM_SLOTS.value
      forms = " ".join([f"{s}+{a}" for (s, a) in zip(stems, affixes)])
      if "#DEF#" in forms:
        continue
      signature = ",".join(signature)
      paradigm = ",".join(affixes)
      entries.append(
        {
          "signature": signature,
          "endings": paradigm,
          "forms": forms,
        }
      )
    return entries, num_slots


def create_examples():
  entries, num_slots = load_data(LEXICON.value)
  random.seed(len(entries))
  random.shuffle(entries)
  examples, _ = ge.build_example_set(entries)
  return examples, num_slots
