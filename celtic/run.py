import os
import pathlib

from absl import app
from absl import flags
from absl import logging
from jinja2 import Template
from typing import Tuple


BALANCED = flags.DEFINE_bool("balanced", True, "Balanced or biased set")
RUN = flags.DEFINE_bool("run", False, "Run command")
ADOPTION_PROB = flags.DEFINE_float(
  "adoption_prob",
  0.8,
  "Probability of adoption of forms",
)
MUTATION_PROB = flags.DEFINE_float(
  "mutation_prob",
  0.8,
  "Probability of assigning mutation rules",
)
NOVELTY = flags.DEFINE_float(
  "novelty",
  0.9,
  "Novelty setting for adoption policy",
)
NUM_AGENTS = flags.DEFINE_integer("num_agents", 20, "Number of agents")
NITS = flags.DEFINE_integer("nits", 201, "Number of iterations")
NUTTS = flags.DEFINE_integer("nutts", 100, "Number of utterances")
YAML = flags.DEFINE_string("yaml", "run_templ_2.yml", "YAML template to use")
USE_SAMPLE_WEIGHTS = flags.DEFINE_bool(
  "use_sample_weights",
  False,
  "Use sample weights in training decision trees",
)
AGENT_SELECTION = flags.DEFINE_string(
  "agent_selection",
  "random_within_component",
  "Agent selection method for applying rules",
)
SEED = flags.DEFINE_integer("seed", 950, "Seed")


def build_template() -> Tuple[str, str]:
  base = pathlib.Path(__file__).parent.resolve()
  templ = open(f"{base}/{YAML.value}").read().strip()
  forms = "nouns_balanced.txt" if BALANCED.value else "nouns_biased.txt"
  forms = f"{base}/{forms}"
  adjectives = open(f"{base}/adjectives.txt").readlines()
  adjectives = ", ".join(f'"{s.strip()}"' for s in adjectives)
  which = "balanced" if BALANCED.value else "biased"
  nutts = NUTTS.value
  adoption_prob = ADOPTION_PROB.value
  mutation_prob = MUTATION_PROB.value
  yaml = YAML.value.replace(".yml", "")
  base_dir = (
    f"celtic_{yaml}_{SEED.value}_{which}_{nutts}_{adoption_prob}_"
    f"{mutation_prob}_no-{NOVELTY.value}_{AGENT_SELECTION.value}"
  )
  templ = Template(templ).render(
    adoption_prob=adoption_prob,
    mutation_prob=mutation_prob,
    num_agents=NUM_AGENTS.value,
    nutts=nutts,
    forms=forms,
    adjectives=adjectives,
    base_dir=base_dir,
    nits=NITS.value,
    use_sample_weights=str(USE_SAMPLE_WEIGHTS.value).lower(),
    novelty=NOVELTY.value,
    agent_selection=AGENT_SELECTION.value,
    seed=SEED.value,
  )
  return templ, base_dir


def main(unused_argv):
  templ, base_dir = build_template()
  base_dir = f"celtic_yamls/{base_dir}"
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
