import sys
import os

sys.path.append(os.path.abspath("./analysis"))

import AIHistoricalLinguist.get_examples as ge
import jsonlines
import llm
import prompt
import real_data

from absl import app
from absl import flags
from absl import logging

MAX_ROUNDS = flags.DEFINE_integer(
  "max_rounds",
  10,
  "Maximum number of rounds of evaluation."
)
REASONING_EFFORT = flags.DEFINE_enum(
  "reasoning_effort",
  "medium",
  ["medium", "high"],
  "Reasoning effort (for GPT-5).",
)
POS = flags.DEFINE_string(
  "pos",
  "nouns",
  "Part-of-speech claimed for these forms.",
)
OUTPUT = flags.DEFINE_string(
  "output",
  None,
  "Output jsonlines file.",
)


def run_analysis():
  if os.path.isfile(OUTPUT.value):
    os.remove(OUTPUT.value)
  if real_data.LEXICON.value:
    examples_1, nslots = real_data.create_examples()
    examples_2 = ""
  else:
    flags.mark_flag_as_required("lexicons")
    component_lexicons = ge.get_dialect_centroid_lexicons()
    examples_1, items = ge.build_example_set(component_lexicons[0])
    examples_2, _ = ge.build_example_set(component_lexicons[1], items=items)
    nslots = len(component_lexicons[0][0]["forms"].split())
  rating = -1
  client = llm.client()
  previous_evaluation = ""
  for rnd in range(MAX_ROUNDS.value):
    logging.info(f"Round {rnd}")
    user_prompt = prompt.build_user_prompt(
      pos=POS.value,
      nslots=nslots,
      examples_1=examples_1,
      examples_2=examples_2,
      rnd=rnd,
      previous_evaluation=previous_evaluation,
    )
    previous_evaluation = llm.llm_predict(
      client=client,
      model_name=llm.MODEL.value,
      system_instructions=prompt.SYSTEM_PROMPT,
      user_prompt=user_prompt,
      max_tokens=4096,
      reasoning_effort=REASONING_EFFORT.value,
    )
    if not previous_evaluation:
      break
    if "NO FURTHER WORK NEEDED" in previous_evaluation:
      break
    previous_evaluation = previous_evaluation.strip()
    rating = previous_evaluation.split("<RATING>")[-1].split("</RATING>")[0]
    elt = {
      "user_prompt": user_prompt,
      "round": rnd,
      "rating": rating,
      "evaluation": previous_evaluation,
    }
    with jsonlines.open(OUTPUT.value, "a") as writer:
      writer.write(elt)


def main(unused_argv):
  run_analysis()


if __name__ == "__main__":
  flags.mark_flag_as_required("output")
  app.run(main)
