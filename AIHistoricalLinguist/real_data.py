import sys
import os

sys.path.append(os.path.abspath("analysis"))

import AIHistoricalLinguist.get_examples as ge
import csv
import random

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


def create_disguise_table() -> Dict[str, str]:
  table = {
    "b": "p",
    "c": "j",
    "d": "t",
    "f": "v",
    "g": "k",
    "h": "h",
    "j": "c",
    "k": "g",
    "l": "r",
    "m": "m",
    "n": "n",
    "p": "b",
    "q": "q",
    "r": "l",
    "s": "z",
    "t": "d",
    "vwxz": "f",
    "w": "w",
    "xz": "x",
    "z": "s",
    "a": "a",
    "e": "o",
    "i": "u",
    "u": "i",
    "o": "e",
  }
  return table


def disguise(form: str, table: Dict[str, str]) -> str:
  output = [table[c] if c in table else c for c in form]
  return "".join(output)


def create_examples():
  entries, num_slots = load_data(LEXICON.value)
  random.seed(len(entries))
  random.shuffle(entries)
  if DISGUISE.value:
    table = create_disguise_table()
    for elt in entries:
      elt["endings"] = disguise(elt["endings"], table)
      elt["forms"] = disguise(elt["forms"], table)
  examples, _ = ge.build_example_set(entries)
  return examples, num_slots


def main(unused_argv):
  examples, _ = create_examples()
  for e in examples:
    print(e)


if __name__ == "__main__":
  from absl import app
  app.run(main)
