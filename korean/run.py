import os
import pathlib

from absl import app
from absl import flags
from absl import logging
from jinja2 import Template
from typing import Tuple


RUN = flags.DEFINE_bool("run", False, "Run command")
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


def build_template() -> Tuple[str, str]:
  base = pathlib.Path(__file__).parent.resolve()
  templ = open(f"{base}/run_templ.yml").read().strip()
  forms = "nouns.txt"
  forms = f"{base}/{forms}"
  base_dir = (
    f"korean_{BREADTH.value}_{NUTTS.value}_"
    f"{ADOPTION_PROB.value}_{CHANGE_PROB.value}"
  )
  templ = Template(templ).render(
    adoption_prob=ADOPTION_PROB.value,
    change_prob=CHANGE_PROB.value,
    nutts=NUTTS.value,
    breadth=BREADTH.value,
    forms=forms,
    base_dir=base_dir,
    nits=NITS.value,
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
