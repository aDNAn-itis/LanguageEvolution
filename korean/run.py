import os
import pathlib

from absl import app
from absl import flags
from absl import logging
from jinja2 import Template
from typing import Tuple


RUN = flags.DEFINE_bool("run", False, "Run command")
COUNT = flags.DEFINE_integer(
  "count",
  400,
  "Use the first --count nouns",
)
ADOPTION_PROB = flags.DEFINE_float(
  "adoption_prob",
  0.8,
  "Probability of adoption of forms",
)
CHANGE_PROB = flags.DEFINE_float(
  "change_prob",
  0.8,
  "Probability of adopting the -ka rule",
)
NOVELTY = flags.DEFINE_float(
  "novelty",
  0.9,
  "Novelty setting for adoption policy",
)
NITS = flags.DEFINE_integer("nits", 201, "Number of iterations")
NUTTS = flags.DEFINE_integer("nutts", 100, "Number of utterances")
NUM_AGENTS = flags.DEFINE_integer("num_agents", 20, "Number of agents")
FIRST_TREE = flags.DEFINE_integer("first_tree", 100, "Tick for first tree")
SECOND_TREE = flags.DEFINE_integer("second_tree", 200, "Tick for second tree")
USE_SAMPLE_WEIGHTS = flags.DEFINE_bool(
  "use_sample_weights",
  False,
  "Weight samples by stem frequencies.",
)
TEMPL = flags.DEFINE_string("templ", "run_templ_2.yml", "YAML template")
OUTPUT_BASE = flags.DEFINE_string(
  "output_base",
  "korean",
  "Base for data output",
)


def build_template() -> Tuple[str, str]:
  base = pathlib.Path(__file__).parent.resolve()
  forms = "nouns.txt"
  forms = f"{base}/{forms}"
  templ = open(f"{base}/{TEMPL.value}").read().strip()
  use_sample_weights = str(USE_SAMPLE_WEIGHTS.value).lower()
  base_dir = (
    f"{OUTPUT_BASE.value}_"
    f"usw-{use_sample_weights}_"
    f"count-{COUNT.value}_"
    f"nutts-{NUTTS.value}_"
    f"ap-{ADOPTION_PROB.value}_"
    f"cp-{CHANGE_PROB.value}_"
    f"no-{NOVELTY.value}"
  )
  templ = Template(templ).render(
    count=COUNT.value,
    adoption_prob=ADOPTION_PROB.value,
    change_prob=CHANGE_PROB.value,
    nutts=NUTTS.value,
    forms=forms,
    base_dir=base_dir,
    nits=NITS.value,
    num_agents=NUM_AGENTS.value,
    first_tree=FIRST_TREE.value,
    second_tree=SECOND_TREE.value,
    use_sample_weights=use_sample_weights,
    novelty=NOVELTY.value,
  )
  return templ, base_dir


def main(unused_argv):
  templ, base_dir = build_template()
  base_dir = f"data/korean_yamls/{base_dir}"
  os.makedirs(base_dir, exist_ok=True)
  yaml = f"{base_dir}/run.yml"
  with open(yaml, "w") as fp:
    fp.write(f"{templ}\n")
  cmd = f"python3 run.py {yaml}"
  if RUN.value:
    logging.info(f"Running {cmd}")
    os.system(cmd)
  else:
    logging.info(f"Run the following:\n{cmd}")


if __name__ == "__main__":
  app.run(main)
