"""Create an sbatch CPU launcher to run multiple simulations.

Computes all possible experiments given a set of specifications, for now
instantiated in yaml.py.  Defines a script for each experement, then groups each
of these into a set of metascripts each containing up to --max_per_submit
instances to be run in parallel. Typically about 40 instances can be run at the
same time without overrunning resources. These metascripts are then run
serially, with the nth instance depending upon the completion of the (n-1)st.

By default the scripts and metadcript is set up but not run. This is controlled
by the flag --run_command.
"""
import launcher.yaml as y
import os

from absl import app
from absl import flags
from jinja2 import Template


MAX_PER_SUBMIT = flags.DEFINE_integer(
  "max_per_submit",
  40,
  "Maximum number of jobs to submit at one time",
)
JOB_NAME = flags.DEFINE_string(
  "job_name",
  "language_evolution",
  "Job base name",
)
DATA_DIR = flags.DEFINE_string(
  "data_dir",
  "outputs",
  "Output directory for scripts, and subdirectory of data/ for data",
)
SBATCH_OUTPUT_DIR = flags.DEFINE_string(
  "sbatch_output_dir",
  "sbatch_output",
  "Output directory for sbatch logs",
)
STEM_TEMPLATE = flags.DEFINE_string(
  "stem_template",
  "S_CVCVCj",
  "Stem template to use",
)
AFFIX_TEMPLATE = flags.DEFINE_string(
  "affix_template",
  "S_VC",
  "Affix template to use",
)
DIALECT_DIFFERENT_STEMS = flags.DEFINE_integer(
  "dialect_different_stems",
  20,
  "Number of stems that may be different in a dialect",
)
DIALECT_DIFFERENT_AFFIXES = flags.DEFINE_integer(
  "dialect_different_affixes",
  0,
  "Number of affixes that may be different in a dialect",
)
NUMBER_OF_DIALECTS = flags.DEFINE_integer(
  "number_of_dialects",
  4,
  "Number of dialects",
)
NUMBER_OF_AGENTS = flags.DEFINE_integer(
  "number_of_agents",
  10,
  "Number of agents",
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
  250,
  "Number of iterations",
)
SEEDS = flags.DEFINE_list(
  "seeds",
  ["42"],
  "Seeds to use",
)
NETWORK_TYPE = flags.DEFINE_list(
  "network_type",
  ["scale_free", "log_normal", "erdos_renyi", "complete"],
  "Network types",
)
ADOPTION_POLICY = flags.DEFINE_list(
  "adoption_policy",
  ["bernoulli", "degree", "cumulative"],
  "Adoption policies",
)
FORM_IS_TARGET = flags.DEFINE_list(
  "form_is_target",
  ["true", "false"],
  "Settings for whether the form is the target for borrowing stems and "
  "affixes",
)
CASCADE_AGENT_SELECTION = flags.DEFINE_list(
  "cascade_agent_selection",
  [
    "random",
    "component",
    "all",
    "degree_high",
    "degree_low",
  ],
  "Cascade agent selection choices",
)
COMPRESSION = flags.DEFINE_list(
  "compression",
  ["true", "false"],
  "Whether just to use tree-based selection or `drastic` compression too",
)
COMPRESSION_START = flags.DEFINE_integer(
  "compression_start",
  30,
  "At what step to turn on compression, if it is used.",
)
ALLOW_ALL_INITIAL_RULES = flags.DEFINE_bool(
  "allow_all_initial_rules",
  True,
  "Whether one may also apply all rules up front instead of introducing "
  "cascades",
)
CREATE_DENDROGRAMS = flags.DEFINE_bool(
  "create_dendrograms",
  True,
  "Whether or not to create dendrograms at the end of each experiments.",
)
RULES = flags.DEFINE_list(
  "rules",
  [
    "<CASCADE>",
    "Fronting",
    "Fortition",
    "<CASCADE>",
    "Deaccent",
    "IambicReversal",
    "ReduceVowel",
    "<CASCADE>",
    "LatinVowelAssimilation",
    "VowelDeletion",
  ],
  "List of rules with cascade-event delimiters",
)

# TODO(rws): Need to have a way of controlling the rule batches to use.

RUN_COMMAND = flags.DEFINE_bool(
  "run_command",
  False,
  "Run the launcher script after creating it",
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


def parse_rules():
  all_rules = []
  rules = []
  for rule in RULES.value:
    if rule == "<CASCADE>":
      if rules:
        all_rules.append(rules)
        rules = []
    else:
      rules.append(rule)
  if rules:
    all_rules.append(rules)
  return all_rules


def set_vars():
  y.DATA_DIR = DATA_DIR.value
  y.STEM_TEMPLATE = STEM_TEMPLATE.value
  y.AFFIX_TEMPLATE = AFFIX_TEMPLATE.value
  y.DIALECT_DIFFERENT_STEMS = DIALECT_DIFFERENT_STEMS.value
  y.DIALECT_DIFFERENT_AFFIXES = DIALECT_DIFFERENT_AFFIXES.value
  y.NUMBER_OF_DIALECTS = NUMBER_OF_DIALECTS.value
  y.NUMBER_OF_AGENTS = NUMBER_OF_AGENTS.value
  y.NUMBER_OF_STEMS = NUMBER_OF_STEMS.value
  y.NUMBER_OF_AFFIXES = NUMBER_OF_AFFIXES.value
  y.ITERATIONS = ITERATIONS.value
  y.SEEDS = [int(s) for s in SEEDS.value]
  y.NETWORK_TYPE = NETWORK_TYPE.value
  y.ADOPTION_POLICY = ADOPTION_POLICY.value
  y.FORM_IS_TARGET = [
    True if s.lower() == "true" else False for s in FORM_IS_TARGET.value
  ]
  y.CASCADE_AGENT_SELECTION = CASCADE_AGENT_SELECTION.value
  y.COMPRESSION = [
    True if s.lower() == "true" else False for s in COMPRESSION.value
  ]
  y.COMPRESSION_START = COMPRESSION_START.value
  y.ALLOW_ALL_INITIAL_RULES = ALLOW_ALL_INITIAL_RULES.value
  y.CREATE_DENDROGRAMS = CREATE_DENDROGRAMS.value
  y.RULES = parse_rules()


def main(unused_argv):
  set_vars()
  scripts, script_dir = y.construct_yamls_and_scripts()
  length = len(scripts)
  print(f"Created {length} experiments")
  print(f"Splitting into groups of {MAX_PER_SUBMIT.value}")
  left = 0
  idx = 0
  meta_scripts = []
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
  if RUN_COMMAND.value:
    print("Running command")
    os.system(launcher)
  else:
    print("Run the above command manually")


if __name__ == "__main__":
  app.run(main)
