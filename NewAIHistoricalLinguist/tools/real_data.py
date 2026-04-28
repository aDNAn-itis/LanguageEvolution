import sys
import os

sys.path.append(os.path.abspath("analysis"))

import NewAIHistoricalLinguist.tools.get_examples as ge
import csv
import random

from NewAIHistoricalLinguist.tools.disguise_2 import disguise
from absl import flags
from collections import defaultdict
from typing import Dict, Tuple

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
NEW_STYLE = flags.DEFINE_bool("new_style", False, "New style")


def load_old_style_csv(path: str) -> Tuple[Dict[str, str], int]:
  entries = []
  with open(path) as s:
    reader = csv.reader(s, delimiter="\t", quotechar='"')
    rows = [r for r in reader]
    hdr = rows[0]
    body = rows[1:]
    indices = {h: hdr.index(h) for h in hdr}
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
  return entries, num_slots


def load_new_style_csv(path: str) -> Tuple[Dict[str, str], int]:
  entries = []
  current_lexeme = ""
  stems = []
  affixes = []
  num_slots = -1

  def make_signature(stems):
    idx = 0
    seen = {}
    signature = []
    for stem in stems:
      if stem not in seen:
        seen[stem] = idx
        idx += 1
      assert seen[stem] < 16
      signature.append(f"{seen[stem]:x}")
    return "".join(signature)

  def make_entry(lexeme, stems, affixes, num_slots):
    if not affixes:
      return num_slots
    num_slots = len(affixes)
    signature = make_signature(stems)
    if NUM_SLOTS.value > 0:
      signature = signature[:NUM_SLOTS.value]
      stems = stems[:NUM_SLOTS.value]
      affixes = affixes[:NUM_SLOTS.value]
      num_slots = NUM_SLOTS.value
    forms = " ".join([f"{s}+{a}" for (s, a) in zip(stems, affixes)])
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
    return num_slots

  with open(path) as s:
    reader = csv.reader(s, delimiter=",", quotechar='"')
    rows = [r for r in reader]
    hdr = rows[0]
    body = rows[1:]
    indices = {h: hdr.index(h) for h in hdr}
    for entry in body:
      lexeme = entry[indices["lexeme"]].split("_")[0]
      if lexeme != current_lexeme:
        if current_lexeme:
          num_slots = make_entry(current_lexeme, stems, affixes, num_slots)
        current_lexeme = lexeme
        stems = []
        affixes = []
      affixes.append(entry[indices["suffix"]])
      stems.append(entry[indices["stem"]])
  num_slots = make_entry(current_lexeme, stems, affixes, num_slots)
  return entries, num_slots


def load_data(path: str) -> Tuple[Dict[str, str], int]:
  entries, num_slots = (
    load_new_style_csv(path) if NEW_STYLE.value else load_old_style_csv(path)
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
