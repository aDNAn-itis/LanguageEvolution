"""Metascript to create metascripts for experiment launching.
"""

import glob
import os
import random

from absl import app
from absl import flags
from absl import logging
from jinja2 import Template
from typing import Sequence, Union

EXPERIMENT_DIR = flags.DEFINE_string(
  "experiment_dir",
  "experiment_batches",
  "Experiment directory path",
)
NUMBER_OF_AGENTS = flags.DEFINE_integer(
  "number_of_agents",
  10,
  "Number of agents",
)
RUN_SCRIPTS = flags.DEFINE_bool(
  "run_scripts",
  False,
  "Run the created metascripts",
)


# Sets form_is_target, which now only applies to stems.
SCRIPT = Template(

r"""

#!/bin/bash
# Rules: {{ rules }}
# Productivity: {{ productivity }}
python3 launcher/make_launcher.py \
        --max_per_submit=10 \
        --data_dir="{{ data_dir }}/{{ experiment }}_output" \
        --job_name="language_evolution_{{ experiment }}" \
        --adoption_policy=bernoulli \
        --form_is_target=true \
        --number_of_stems=500 \
        --number_of_affixes=6 \
        --number_of_agents={{ number_of_agents }} \
        --noallow_all_initial_rules \
        --seeds={{ seeds }} \
        --iterations=5_000 \
        --network_type=scale_free \
        --cascade_agent_selection=degree_low \
        --stem_template="{{ stem_template }}" \
        --affix_template="{{ affix_template }}" \
        --compression=true \
        --rules="{{ rules }}" \
        --compression_start=1_000 \
        --dialect_different_affixes=1 \
        --run_command

""".strip()

)


def compile_rule_suggestions() -> Sequence[Sequence[Union[int, str]]]:
  feeding_data = glob.glob(
    "experiment_master/feeding_data/rules_*.tsv"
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


def main(unused_argv):
  random.seed(42)
  suggestions = compile_rule_suggestions()
  os.makedirs(EXPERIMENT_DIR.value, exist_ok=True)
  shell_dir = f"{EXPERIMENT_DIR.value}/scripts"
  os.makedirs(shell_dir, exist_ok=True)

  def setup(seed, stem, affix, rules, productivity):
    experiment = make_experiment(stem, affix, productivity)
    script = SCRIPT.render(
      experiment=experiment,
      seeds=seed,
      stem_template=stem,
      affix_template=affix,
      rules=rules,
      productivity=productivity,
      data_dir=EXPERIMENT_DIR.value,
      number_of_agents=NUMBER_OF_AGENTS.value,
    )
    shell = f"{shell_dir}/{experiment}_{seed}.sh"
    with open(shell, "w") as s:
      s.write(f"{script}\n")
    os.chmod(shell, 0o755)
    return shell

  shells = []
  for seed, stem, affix, low, high in suggestions:
    shells.append(setup(seed, stem, affix, low, "low"))
    shells.append(setup(seed, stem, affix, high, "high"))
  if RUN_SCRIPTS.value:
    for shell in shells:
      msg = f"Running {shell}"
      logging.info(msg)
      os.system(shell)


if __name__ == "__main__":
  app.run(main)
