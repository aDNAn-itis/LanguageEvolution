import sys
import os

sys.path.append(os.path.abspath("analysis"))

import NewAIHistoricalLinguist.tools.get_examples as ge
import csv
import random

from NewAIHistoricalLinguist.tools.disguise_2 import disguise
from absl import flags
from collections import defaultdict
from typing import Dict, Sequence, Tuple, Union

REAL_LEXICON = flags.DEFINE_string(
  "real_lexicon",
  None,
  "Path to TSV file with lexicon with real examples.",
)
NUM_SLOTS = flags.DEFINE_integer(
  "num_slots",
  -1,
  "Use first n slots for each set of forms",
)
DISGUISE = flags.DEFINE_bool("disguise", False, "Disguise the forms")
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
      lexeme = entry[indices["lexeme_id"]].split("_")[0]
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
      signature = "".join(signature)
      paradigm = ",".join(affixes)
      entries.append(
        {
          "stem": lexeme,
          "forms": forms,
          "stem_alternant_forms": stems,
          "signature": signature,
          "endings": paradigm,
          "paradigm": paradigm,
        }
      )
    paradigms = {}
    idx = 0
    for entry in entries:
      paradigm = entry["paradigm"]
      if paradigm in paradigms:
        continue
      paradigms[paradigm] = idx
      idx += 1
    for entry in entries:
      idx = paradigms[entry["paradigm"]]
      entry["paradigm"] = f"Paradigm {idx}"

    def disguise_entries(entries):
      for entry in entries:
        entry["stem"] = disguise(entry["stem"])
        entry["stem_alternant_forms"] = disguise(
          entry["stem_alternant_forms"]
        )
        entry["forms"] = disguise(entry["forms"])
        entry["endings"] = disguise(entry["endings"])

    if DISGUISE.value:
      disguise_entries(entries)

    return entries, num_slots
