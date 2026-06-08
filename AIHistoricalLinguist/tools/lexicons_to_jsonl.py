"""Create a set of one or more example lexicons --- one per dialect.

Assumes the output of a simulation where the one selects the tick (defaults to
the final tick for the directory of lexicons), and loads the lexicons for that
tick from all the agents. It divides lexicons into dialects and finds the
centroid agent for each dialect. Then it outputs each centroid agent's lexicon
to a JSONL where each line corresponds to a lexical form and its inflections,
with the entries:

lexeme:
stem_alternant_signature:
stem_alternant_forms:
paradigm_number:
affixes:
forms:

Lexical items are ordered as in the original lexicon, i.e. in decreasing
frequency.
"""
import os
import sys
sys.path.append(os.path.abspath("./analysis"))

import jsonlines
import glob
import NewAIHistoricalLinguist.tools.get_examples as ge
import NewAIHistoricalLinguist.tools.real_data as rd

from absl import app
from absl import flags
from typing import Dict


TICK = flags.DEFINE_integer("tick", -1, "Tick to use")
LEXDIR = flags.DEFINE_string("lexdir", None, "Directory with lexicons")
JSONL = flags.DEFINE_string("jsonl", None, "Basename for JSONL")
MB = flags.DEFINE_string("mb", "+", "Morpheme boundary symbol")


def write_jsonl(
    lexicon: Dict[str, str],
    output: str,
) -> None:
  with jsonlines.open(output, "w") as writer:
    for item in lexicon:
      if isinstance(item["forms"], list):
        forms = item["forms"]
      else:
        forms = item["forms"].split()
      stem_alternant_forms = [s.split(MB.value, 1)[0] for s in forms]
      if isinstance(item["endings"], list):
        endings = item["endings"]
      else:
        endings = [e.strip() for e in item["endings"].split(",")]
      elt = {
        "lexeme": item["stem"],
        "stem_alternant_signature": item["signature"],
        "paradigm_number": item["paradigm"],
        "stem_alternant_forms": stem_alternant_forms,
        "affixes": endings,
        "forms": forms,
      }
      writer.write(elt)


def get_lexicons() -> None:
  tick = TICK.value
  if tick == -1:
    maxtick = tick
    for path in glob.glob(f"{LEXDIR.value}/*_lexicon.txt"):
      tick = int(path.split("_")[-2])
      if tick > maxtick:
        maxtick = tick
    tick = maxtick
  path_glob = f"{LEXDIR.value}/*_{tick}_lexicon.txt"
  centroid_lexicons = ge.get_dialect_centroid_lexicons(path_glob)
  for dial, lexicon in enumerate(centroid_lexicons):
    output = f"{JSONL.value}_{dial:02d}.jsonl"
    write_jsonl(lexicon=lexicon, output=output)


def load_real_data(lexicon: str) -> None:
  entries, _ = rd.load_data(lexicon)
  output = f"{JSONL.value}_00.jsonl"
  write_jsonl(lexicon=entries, output=output)


def main(unused_argv):
  if rd.REAL_LEXICON.value:
    load_real_data(rd.REAL_LEXICON.value)
  else:
    flags.mark_flag_as_required("lexdir")
    get_lexicons()


if __name__ == "__main__":
  flags.mark_flag_as_required("jsonl")
  app.run(main)
