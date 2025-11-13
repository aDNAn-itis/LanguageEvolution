"""Metascript to create metascripts for experiment launching.
"""

import glob
import jsonlines
import os
import random

from absl import app
from absl import flags
from absl import logging
from jinja2 import Template
from typing import Any, Dict, Sequence, Union

DATA_DIR = flags.DEFINE_string(
  "data_dir",
  "experiment_batches",
  "Output directory for scripts, and subdirectory of data/ for data",
)
DIALECT_DIFFERENT_STEMS = flags.DEFINE_integer(
  "dialect_different_stems",
  20,
  "Number of stems that may be different in a dialect",
)
DIALECT_DIFFERENT_AFFIXES = flags.DEFINE_integer(
  "dialect_different_affixes",
  1,
  "Number of affixes that may be different in a dialect",
)
NUMBER_OF_DIALECTS = flags.DEFINE_integer(
  "number_of_dialects",
  4,
  "Number of dialects",
)
NUMBER_OF_AGENTS = flags.DEFINE_integer(
  "number_of_agents",
  20,
  "Number of agents",
)
UTTERANCE_LENGTH = flags.DEFINE_integer(
  "utterance_length",
  100,
  "Utterance length",
)
NUMBER_OF_STEMS = flags.DEFINE_integer(
  "number_of_stems",
  500,
  "Number of stems",
)
NUMBER_OF_AFFIXES = flags.DEFINE_integer(
  "number_of_affixes",
  6,
  "Number of affixes",
)
ITERATIONS = flags.DEFINE_integer(
  "iterations",
  5_000,
  "Number of iterations",
)
NETWORK_TYPE = flags.DEFINE_list(
  "network_type",
  ["scale_free"],
  "Network types",
)
ADOPTION_POLICY = flags.DEFINE_list(
  "adoption_policy",
  ["bernoulli"],
  "Adoption policies",
)
ADOPTION_PROB = flags.DEFINE_float(
  "adoption_prob",
  0.05,
  "Adoption probability",
)
FORM_IS_TARGET = flags.DEFINE_list(
  "form_is_target",
  ["true"],
  "Settings for whether the form is the target for borrowing stems and "
  "affixes",
)
CASCADE_AGENT_SELECTION = flags.DEFINE_list(
  "cascade_agent_selection", ["degree_low"], "Cascade agent selection choices",
)
SPLIT_STEP = flags.DEFINE_integer(
  "split_step",
  -1,
  "Split the population in 2 at this step",
)
COMPRESSION = flags.DEFINE_list(
  "compression",
  ["drastic"],
  "Compression method names to sweep (use 'none' to skip compression).",
)
COMPRESSION_START = flags.DEFINE_integer(
  "compression_start",
  1_000,
  "At what step to turn on compression, if it is used.",
)
COMPRESSION_INTERVAL = flags.DEFINE_integer(
  "compression_interval",
  1,
  "How many scheduled refinements to wait between compression passes.",
)
COMPRESSION_THRESH = flags.DEFINE_float(
  "compression_thresh",
  0.6,
  "Threshold for compression.",
)
COMPRESSION_PARADIGM_THRESH = flags.DEFINE_float(
  "compression_paradigm_thresh",
  0.0,
  "Threshold for compression of paradigms.",
)
COMPRESSION_WEIGHTED = flags.DEFINE_bool(
  "compression_weighted",
  False,
  "Whether to weight compression statistics by stem probability.",
)
ALLOW_ALL_INITIAL_RULES = flags.DEFINE_bool(
  "allow_all_initial_rules",
  False,
  "Whether one may also apply all rules up front instead of introducing "
  "cascades",
)
CREATE_DENDROGRAMS = flags.DEFINE_bool(
  "create_dendrograms",
  True,
  "Whether or not to create dendrograms at the end of each experiments.",
)
FEEDING_DATA = flags.DEFINE_string(
  "feeding_data",
  "rules_*.tsv",
  "Glob for rules from feeding_data subdirectory to use --- defaults to all",
)


def compile_rule_suggestions() -> Sequence[Sequence[Union[int, str]]]:
  feeding_data = glob.glob(
    f"experiment_master/feeding_data/{FEEDING_DATA.value}"
  )
  data = []

  def cascadify_rules(rules):
    rules = rules.split(",")
    cascade = []
    for i in range(0, len(rules), 2):
      cascade.extend(rules[i:i + 2])
      cascade.append("<CASCADE>")
    return ",".join(cascade)

  for path in feeding_data:
    toks = path.split("/")[-1].replace(".tsv", "").split("_")
    seed = int(toks[1])
    # TODO(rws): This will break if we don't have the S_ prefix in the stem
    # specification:
    stem = f"{toks[2]}_{toks[3]}"
    affix = f"{toks[4]}_{toks[5]}"
    low_mutation = []
    high_mutation = []
    with open(path) as s:
      for line in s:
        rules, prop = line.strip("\t").split("\t")
        rules = rules.replace(":", "")
        if len(rules.split(",")) < 3:
          continue
        prop = float(prop)
        if prop < 0.3:
          low_mutation.append(rules)
        elif prop > 0.8:
          high_mutation.append(rules)
    data.append(
      [
        seed,
        stem,
        affix,
        cascadify_rules(random.choice(low_mutation)),
        cascadify_rules(random.choice(high_mutation)),
      ]
    )
  return data


def make_experiment(stem: str, affix: str, productivity: str):
  return f"expt_{stem}_{affix}_{productivity}"


def make_entry() -> Dict[str, Any]:
  return {
    "data_dir": DATA_DIR.value,
    "number_of_stems": NUMBER_OF_STEMS.value,
    "number_of_affixes": NUMBER_OF_AFFIXES.value,
    "dialect_different_stems": DIALECT_DIFFERENT_STEMS.value,
    "dialect_different_affixes": DIALECT_DIFFERENT_AFFIXES.value,
    "number_of_dialects": NUMBER_OF_DIALECTS.value,
    "iterations": ITERATIONS.value,
    "network_type": NETWORK_TYPE.value,
    "adoption_policy": ADOPTION_POLICY.value,
    "adoption_prob": ADOPTION_PROB.value,
    "form_is_target": FORM_IS_TARGET.value,
    "cascade_agent_selection": CASCADE_AGENT_SELECTION.value,
    "compression": COMPRESSION.value,
    "compression_start": COMPRESSION_START.value,
    "compression_interval": COMPRESSION_INTERVAL.value,
    "compression_thresh": COMPRESSION_THRESH.value,
    "compression_paradigm_thresh": COMPRESSION_PARADIGM_THRESH.value,
    "compression_weighted": COMPRESSION_WEIGHTED.value,
    "allow_all_initial_rules": ALLOW_ALL_INITIAL_RULES.value,
    "create_dendrograms": CREATE_DENDROGRAMS.value,
    "number_of_agents": NUMBER_OF_AGENTS.value,
    "utterance_length": UTTERANCE_LENGTH.value,
    "split_step": SPLIT_STEP.value,
  }


def setup() -> Dict[str, Any]:
  random.seed(42)
  suggestions = compile_rule_suggestions()
  os.makedirs(DATA_DIR.value, exist_ok=True)
  jsonl_dir = f"{DATA_DIR.value}/jsonl"
  os.makedirs(jsonl_dir, exist_ok=True)

  entries = []
  for seed, stem, affix, low, high in suggestions:
    for r, p in [(low, "low"), (high, "high")]:
      entry = make_entry()
      entry.update(
        {
          "seed": [seed],
          "stem_template": stem,
          "affix_template": affix,
          "rules": r,
          "productivity": p,
        }
      )
      # Update the data directory:
      data_dir = (
        f'{entry["data_dir"]}/{entry["stem_template"]}_'
        f'{entry["affix_template"]}_{entry["productivity"]}'
      )
      entry["data_dir"] = data_dir
      os.makedirs(data_dir, exist_ok=True)
      entries.append(entry)

  with jsonlines.open(f"{jsonl_dir}/experiment_params.jsonl", "w") as s:
    s.write_all(entries)
  return entries


if __name__ == "__main__":
  app.run(main)
