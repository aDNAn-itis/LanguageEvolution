"""Create an sbatch CPU launcher to run multiple simulations.

Computes all possible experiments given a set of specifications, for now
instantiated in yaml.py.  Defines a script for each experiment, then groups each
of these into a set of metascripts each containing up to --max_per_submit
instances to be run in parallel. Typically about 40 instances can be run at the
same time without overrunning resources. These metascripts are then run
serially, with the nth instance depending upon the completion of the (n-1)st.

By default the scripts and metadcript is set up but not run. This is controlled
by the flag --run_command.
"""
import experiment_master.create_experiments as ce
import launcher.yaml as y
import os

from absl import app
from absl import flags
from jinja2 import Template
from typing import Sequence, Tuple


JOB_NAME = flags.DEFINE_string(
  "job_name",
  "language_evolution",
  "Job base name",
)
MAX_PER_SUBMIT = flags.DEFINE_integer(
  "max_per_submit",
  10,
  "Maximum number of jobs to submit at one time",
)
RUN_SCRIPTS = flags.DEFINE_bool(
  "run_scripts",
  False,
  "Run the created metascripts",
)
SBATCH_OUTPUT_DIR = flags.DEFINE_string(
  "sbatch_output_dir",
  "sbatch_output",
  "Output directory for sbatch logs",
)


SBATCH_HDR = Template(

"""

#!/bin/bash
#SBATCH --job-name={{ name }}
#SBATCH --output={{ sbatch_output_dir }}/%x-%j.out
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={{ n_cpus }}
#SBATCH --mem=8G
#SBATCH --time=120:00:00

""".strip()

)


def parse_rules(entry):
  all_rules = []
  rules = []
  for rule in entry["rules"].split(","):
    if rule == "<CASCADE>":
      if rules:
        all_rules.append(rules)
        rules = []
    else:
      rules.append(rule)
  if rules:
    all_rules.append(rules)
  return all_rules


def set_vars(entry):
  y.DATA_DIR = entry["data_dir"]
  y.STEM_TEMPLATE = entry["stem_template"]
  y.AFFIX_TEMPLATE = entry["affix_template"]
  y.DIALECT_DIFFERENT_STEMS = entry["dialect_different_stems"]
  y.DIALECT_DIFFERENT_AFFIXES = entry["dialect_different_affixes"]
  y.NUMBER_OF_DIALECTS = entry["number_of_dialects"]
  y.NUMBER_OF_AGENTS = entry["number_of_agents"]
  y.UTTERANCE_LENGTH = entry["utterance_length"]
  y.NUMBER_OF_STEMS = entry["number_of_stems"]
  y.NUMBER_OF_AFFIXES = entry["number_of_affixes"]
  y.ITERATIONS = entry["iterations"]
  y.SEEDS = entry["seed"]
  y.NETWORK_TYPE = entry["network_type"]
  y.ADOPTION_POLICY = entry["adoption_policy"]
  y.ADOPTION_PROB = entry["adoption_prob"]
  y.FORM_IS_TARGET = [
    True if s.lower() == "true" else False for s in entry["form_is_target"]
  ]
  y.CASCADE_AGENT_SELECTION = entry["cascade_agent_selection"]
  y.COMPRESSION = [
    True if s.lower() == "true" else False for s in entry["compression"]
  ]
  y.COMPRESSION_START = entry["compression_start"]
  y.COMPRESSION_THRESH = entry["compression_thresh"]
  y.COMPRESSION_WEIGHTED = entry["compression_weighted"]
  y.COMPRESSION_PARADIGM_THRESH = entry["compression_paradigm_thresh"]
  y.COMPRESSION_METHOD = entry["compression_method"]
  y.ALLOW_ALL_INITIAL_RULES = entry["allow_all_initial_rules"]
  y.CREATE_DENDROGRAMS = entry["create_dendrograms"]
  y.PRODUCTIVITY = entry["productivity"]
  y.SPLIT_STEP = entry["split_step"]
  y.RULES = parse_rules(entry)


def setup_scripts(entries) -> Tuple[Sequence[str], str]:
  scripts = []
  idx = 0
  for entry in entries:
    set_vars(entry)
    subscripts, _ = y.construct_yamls_and_scripts(idx)
    scripts.extend(subscripts)
    idx += len(subscripts)
  return scripts


def main(unused_argv):
  entries = ce.setup()
  scripts = setup_scripts(entries)
  length = len(scripts)
  print(f"Created {length} experiments")
  print(f"Splitting into groups of {MAX_PER_SUBMIT.value}")
  left = 0
  idx = 0
  meta_scripts = []
  script_dir = f"{ce.DATA_DIR.value}/scripts"
  os.makedirs(script_dir, exist_ok=True)
  while left < length:
    subscripts = scripts[left:left + MAX_PER_SUBMIT.value]
    meta_script = f"{script_dir}/meta_script_{idx:02d}.sh"
    meta_scripts.append(meta_script)
    name = f"{JOB_NAME.value}_{idx:02d}"
    hdr = SBATCH_HDR.render(
      name=name,
      n_cpus=len(subscripts),
      sbatch_output_dir=SBATCH_OUTPUT_DIR.value,
    )
    with open(meta_script, "w") as s:
      s.write(f"{hdr}\n")
      s.write("\n")
      for script in subscripts:
        s.write(f"{script} &\n")
      s.write("wait\n")
    os.chmod(meta_script, 0o755)
    left += MAX_PER_SUBMIT.value
    idx += 1
  launcher = f"{script_dir}/launcher.sh"
  with open(launcher, "w") as s:
    s.write("#!/bin/bash\n")
    dep = ""
    for script in meta_scripts:
      s.write(f"jid=$(sbatch {dep}{script} | cut -d ' ' -f4)\n")
      dep = '--dependency=afterok:"$jid" '
  os.chmod(launcher, 0o755)
  print(f"Launcher script: {launcher}")
  if RUN_SCRIPTS.value:
    print("Running scripts")
    os.system(launcher)
  else:
    print("Run the above command manually")


if __name__ == "__main__":
  app.run(main)
