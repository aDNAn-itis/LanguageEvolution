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
BREADTH = flags.DEFINE_enum(
  "breadth",
  "fine",
  ["fine", "broad", "broader", "broadest"],
  "Breadth of classifier per korean.py.",
)
NITS = flags.DEFINE_integer("nits", 201, "Number of iterations")
NUTTS = flags.DEFINE_integer("nutts", 100, "Number of utterances")
USE_SAMPLE_WEIGHTS = flags.DEFINE_bool(
  "use_sample_weights",
  False,
  "Weight samples by stem frequencies.",
)
TEMPL = flags.DEFINE_enum(
  "templ",
  "run_templ",
  ["run_templ", "run_templ_2"],
  "Template to use.",
)


def build_template() -> Tuple[str, str]:
  base = pathlib.Path(__file__).parent.resolve()
  templ = open(f"{base}/{TEMPL.value}.yml").read().strip()
  forms = "nouns.txt"
  forms = f"{base}/{forms}"
  use_sample_weights = str(USE_SAMPLE_WEIGHTS.value).lower()
  if TEMPL.value == "run_templ":
    base_dir = (
      "korean_"
      f"usw-{use_sample_weights}_"
      f"count-{COUNT.value}_"
      f"breadth-{BREADTH.value}_"
      f"nutts-{NUTTS.value}_"
      f"ap-{ADOPTION_PROB.value}_"
      f"cp-{CHANGE_PROB.value}"
    )
  else:
    base_dir = (
      "korean_"
      f"usw-{use_sample_weights}_"
      f"count-{COUNT.value}_"
      "breadth-changing_"
      f"nutts-{NUTTS.value}_"
      f"ap-{ADOPTION_PROB.value}_"
      f"cp-{CHANGE_PROB.value}"
    )
  templ = Template(templ).render(
    count=COUNT.value,
    adoption_prob=ADOPTION_PROB.value,
    change_prob=CHANGE_PROB.value,
    nutts=NUTTS.value,
    breadth=BREADTH.value,
    forms=forms,
    base_dir=base_dir,
    nits=NITS.value,
    use_sample_weights=use_sample_weights,
  )
  return templ, base_dir


def main(unused_argv):
  templ, base_dir = build_template()
  base_dir = f"korean_yamls/{base_dir}"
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
