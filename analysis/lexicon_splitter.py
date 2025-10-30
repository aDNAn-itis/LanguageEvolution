"""Shared library for splitting lexicon into fields.
"""

from typing import Dict, Sequence

FIELDS = [
  ("transfers", int),
  ("borrowed_stem", bool),
  ("signature", str),
  ("paradigm", str),
  ("endings", str),
  ("stem", str),
  ("forms", str),
  ("dialect_idx", int),
  ("component_idx", int),
]


def load_lexicon(path: str) -> Sequence[Dict[str, str]]:
  entries = []
  with open(path) as stream:
    for line in stream:
      line = line.strip("\n")
      toks = line.split("\t")
      entry = {}
      for i, (name, typ) in enumerate(FIELDS):
        try:
          entry[name] = typ(toks[i])
        except IndexError:
          entry[name] = None
      entries.append(entry)
  return entries
