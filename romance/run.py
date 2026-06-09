import os
import pathlib

from absl import app
from absl import flags
from absl import logging
from romance.latin_to_romance import FEATS
from jinja2 import Template
from typing import Tuple


RUN = flags.DEFINE_bool("run", False, "Run command")
MAIN_SEED = flags.DEFINE_integer("main_seed", 123, "Main seed")
ADOPTION_PROB = flags.DEFINE_float(
  "adoption_prob",
  0.2,
  "Probability of adoption of forms",
)
CHANGE_PROB = flags.DEFINE_float(
  "change_prob",
  0.2,
  "Probability of assigning selected changes to agents",
)
NOVELTY = flags.DEFINE_float(
  "novelty",
  0.6,
  "Novelty setting for adoption policy",
)
NUM_AGENTS = flags.DEFINE_integer("num_agents", 50, "Number of agents")
NITS = flags.DEFINE_integer("nits", 301, "Number of iterations")
NUTTS = flags.DEFINE_integer("nutts", 400, "Number of utterances")
YAML = flags.DEFINE_string("yaml", "run_templ.yml", "YAML template to use")
STEM_FORM_IS_TARGET = flags.DEFINE_bool(
  "stem_form_is_target",
  True,
  "Stem form is target",
)
AFFIX_FORM_IS_TARGET = flags.DEFINE_bool(
  "affix_form_is_target",
  False,
  "Affix form is target",
)
SLOT_PROPORTIONAL_WEIGHTING = flags.DEFINE_bool(
  "slot_proportional_weighting",
  True,
  "Use slot-proportion-weighting in adoption policy",
)
SIGMOID_SCALE = flags.DEFINE_float(
  "sigmoid_scale",
  100,
  "Sigmoid scale for slot proportion weighting sigmoid",
)
COMPRESSION_POLICY = flags.DEFINE_enum(
  "compression_policy",
  "snap_to_shape",
  ["snap_to_shape", "drastic", "none"],
  "Compression policy to choose",
)
COMPRESSION_THRESH = flags.DEFINE_float(
  "compression_thresh",
  0.7,
  "Compression threshold",
)
ADOPTION_METHOD = flags.DEFINE_enum(
  "adoption_method",
  "bernoulli",
  ["bernoulli", "degree"],
  "Adoption method",
)
MENTORSHIP_MODE = flags.DEFINE_enum(
  "mentorship_mode",
  "connected",
  ["connected", "random", "one_to_one"],
  "Mentorship mode for new agents",
)
BASE_DIR_DUMP = flags.DEFINE_string(
  "base_dir_dump",
  "scratch/base_dir.txt",
  "Dump for info on base directory",
)
FORMS = flags.DEFINE_string("forms", "verbs.txt", "Base forms to use")
ISC_INTRODUCTION = flags.DEFINE_integer(
  "isc_introduction",
  50,
  "Tick at which -isc affix is introduced",
)
DESTRESS = flags.DEFINE_integer(
  "destress",
  1,
  "Number of ticks after split to introduce destressing for French"
)
SPLIT_POINT = flags.DEFINE_integer(
  "split_point",
  70,
  "Tick at which dialect split is introduced",
)
TICKS_PER_GENERATION = flags.DEFINE_integer(
  "ticks_per_generation",
  10,
  "How many ticks per generation",
)
USE_CLASSES = flags.DEFINE_bool(
  "use_classes",
  False,
  "Use lexical classes if present",
)
NETWORK_KIND = flags.DEFINE_enum(
  "network_kind",
  "scale_free",
  ["scale_free", "log_normal", "erdos_renyi", "complete"],
  "Network topology to use",
)


def build_template() -> Tuple[str, str]:
  base = pathlib.Path(__file__).parent.resolve()
  templ = open(f"{base}/{YAML.value}").read().strip()
  forms = FORMS.value
  forms = f"{base}/{forms}"
  affixes = ", ".join([f'"{f}"' for f in FEATS])
  nutts = NUTTS.value
  adoption_method = ADOPTION_METHOD.value
  adoption_prob = ADOPTION_PROB.value
  change_prob = CHANGE_PROB.value
  yaml = YAML.value.replace(".yml", "")
  novelty = NOVELTY.value
  main_seed = MAIN_SEED.value
  num_agents = NUM_AGENTS.value
  stem_form_is_target = str(STEM_FORM_IS_TARGET.value).lower()
  affix_form_is_target = str(AFFIX_FORM_IS_TARGET.value).lower()
  compression_policy = COMPRESSION_POLICY.value
  compression_thresh = COMPRESSION_THRESH.value
  slot_proportional_weighting = str(SLOT_PROPORTIONAL_WEIGHTING.value).lower()
  mentorship_mode = MENTORSHIP_MODE.value
  sigmoid_scale = SIGMOID_SCALE.value
  isc_introduction = ISC_INTRODUCTION.value
  destress = DESTRESS.value
  split_point = SPLIT_POINT.value
  ticks_per_generation = TICKS_PER_GENERATION.value
  use_classes = str(USE_CLASSES.value).lower()
  network_kind = NETWORK_KIND.value
  base_dir = (
    f"romance_{yaml}_{nutts}_{num_agents}_{adoption_method}_{adoption_prob}"
    f"_{change_prob}_"
    f"no-{novelty}_{stem_form_is_target}_{affix_form_is_target}_{main_seed}_"
    f"{compression_policy}_{compression_thresh}_"
    f"spw-{slot_proportional_weighting}_{mentorship_mode}_{sigmoid_scale}_"
    f"isc_{isc_introduction}_split_{split_point}_ds_{destress}_"
    f"tpg_{ticks_per_generation}_cls_{use_classes}"
  )
  if network_kind != "scale_free":
    base_dir = f"{base_dir}_{network_kind}"
  templ = Template(templ).render(
    adoption_prob=adoption_prob,
    adoption_method=adoption_method,
    change_prob=change_prob,
    num_agents=num_agents,
    nutts=nutts,
    forms=forms,
    affixes=affixes,
    base_dir=base_dir,
    nits=NITS.value,
    novelty=novelty,
    main_seed=main_seed,
    stem_form_is_target=stem_form_is_target,
    affix_form_is_target=affix_form_is_target,
    # NB these are not actually used in the template...
    compression_policy=compression_policy,
    compression_thresh=compression_thresh,
    slot_proportional_weighting=slot_proportional_weighting,
    mentorship_mode=mentorship_mode,
    sigmoid_scale=sigmoid_scale,
    isc_introduction=isc_introduction,
    destress=destress,
    split_point=split_point,
    ticks_per_generation=ticks_per_generation,
    use_classes=use_classes,
    network_kind=network_kind,
  )
  return templ, base_dir


def main(unused_argv):
  templ, base_dir = build_template()
  print(f"Base directory is {base_dir}")
  with open(BASE_DIR_DUMP.value, "w") as fp:
    fp.write(f"{base_dir}\n")
  base_dir = f"romance_yamls/{base_dir}"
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
