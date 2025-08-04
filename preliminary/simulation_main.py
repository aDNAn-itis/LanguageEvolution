"""Main for running simulation with agents."""

import os
import phonrules
import sys

import agent as ag
import morphology as morph
import rule_library as rl
import synonyms as syn

from absl import app
from absl import flags
from absl import logging

from lexicon import Lexicon, TEMPLATES


PROBABILITY_OF_ACCEPTANCE = flags.DEFINE_float(
  "probability_of_acceptance",
  0.01,
  "Global probability of acceptance of a new form in the population.",
)
OUTPUT_BASE = flags.DEFINE_string(
  "output_base",
  "./tmp",
  "Output directory",
)
SCALE_FREE = flags.DEFINE_bool(
  "scale_free",
  True,
  "Population has scale-free network.",
)
NUM_ITER = flags.DEFINE_integer(
  "num_iter",
  1,
  "Number of iterations after initial one.",
)
DIALECT_DIFFERENT_STEMS = flags.DEFINE_integer(
  "dialect_different_stems",
  50,
  "If > 0, generate this many different stems for each "
  "of the num_dialects dialects.",
)
DIALECT_DIFFERENT_AFFIXES = flags.DEFINE_integer(
  "dialect_different_affixes",
  -1,
  "If > 0, generate this many different stems for each "
  "of the num_dialects dialects.",
)
NUM_STEMS = flags.DEFINE_integer(
  "num_stems",
  1000,
  "Number of stems",
)
NUM_AFFIXES = flags.DEFINE_integer(
  "num_affixes",
  10,
  "Number of affixes",
)
NUM_DIALECTS = flags.DEFINE_integer(
  "num_dialects",
  4,
  "Number of dialects.",
)
NUM_AGENTS = flags.DEFINE_integer(
  "num_agents",
  4,
  "Number of agents",
)
MIN_PROB_FOR_SLOT = flags.DEFINE_float(
  "min_prob_for_slot",
  0.0005,
  "Minimum probability of a given slot in a paradigm "
  "to have enough instances to retain.",
)

AFFIX_TEMPLATE = flags.DEFINE_enum(
  "affix_template",
  "S_CVC",
  ["S_CVC", "S_VC", "S_V"],
  "Template for affixes.",
)
STEM_TEMPLATE = flags.DEFINE_enum(
  "stem_template",
  "S_CVCCVCj",
  [k for k in TEMPLATES.keys() if k.startswith("S_")],
  "Template for stems.",
)
STEM_OTHER_TEMPLATES = flags.DEFINE_list(
  "stem_other_templates",
  [],
  "Other templates to use for stem."
)
AFFIX_LIST = flags.DEFINE_list(
  "affix_list",
  [],
  "A list of affixes, overriding --affix_template and --num_affixes",
)
EXPLORE_UPDATES = flags.DEFINE_enum(
  "explore_updates",
  "drastic",
  ["drastic", "tree", ""],
  "Method for exploring updates, if any",
)
EXPLORE_UPDATES_SWITCH = flags.DEFINE_integer(
  "explore_updates_switch",
  -1,
  "If `tree` Switch to `drastic` after this many steps",
)
RULES = flags.DEFINE_list(
  "rules",
  [],
  "If provided, a list of rules that are named in rule_library.py.\n"
  "Current set is:\n"
  "AccentShift, Deaccent, IambicReversal, ReduceVowel, FullReduceVowel\n"
  "ReduceVowelAfterNonAccent, FullReduceVowelAfterNonAccent\n"
  "DelSchwa, VoicingAssimilation, NasalAssimilation, Fronting\n"
  "Apocope, Fortition, VowelAssimilation, VowelDeletion.",
)
THRESH = flags.DEFINE_float(
  "thresh",
  0.9,
  "Threshold for drastic signature reduction",
)
SPLIT_AFFIX_LIST_AMONG_AGENTS = flags.DEFINE_bool(
  "split_affix_list_among_agents",
  False,
  "If affix_list is provided, then if this is True, the affix_list is "
  "assumed to be divided evenly among the agents.",
)

LARGE = float("inf")


def run_population(population, output_file_idx, imagedir):
  try:
    imagedir = os.path.join(OUTPUT_BASE.value, imagedir)
    os.makedirs(imagedir)
  except FileExistsError:
    pass
  morph.SYNONYM_IMAGE_WIDTH_TO_HEIGHT_RATIO = 1  # Since using summary images...
  output_file = f"output_{output_file_idx}.txt"
  with open(f"{OUTPUT_BASE.value}/{output_file}", "w") as stream:
    images = []
    stream.write(
      f"System reward: {population.compute_system_rewards()}\n"
    )
    for agent in population.agents:
      stream.write("*" * 80 + "\n")
      stream.write(f"{agent}\n")
      patterns = agent.morphology.stem_alternate_pattern_stats()
      pattern_probability_mass = agent.morphology.pattern_probability_mass
      for i, pattern in enumerate(patterns):
        support = pattern_probability_mass[pattern]
        stream.write(
          f"Pattern {i}:\t{pattern}\t{support:0.4f}\t"
          f"{len(patterns[pattern])}\n",
        )
        pattern_instances = patterns[pattern][:5]
        for pattern in pattern_instances:
          stream.write(f"{pattern}\n")
      agent.morphology.write_lexicon(
        f"{OUTPUT_BASE.value}/agent_{agent.idx}_{output_file_idx}_lexicon.txt",
      )
      synonym_system = agent.morphology.create_synonym_system()
      stream.write(f"{synonym_system.variation_cost=}\n")
      stream.write(f"{synonym_system.weighted_variation_cost=:0.2f}\n")
      stream.write(f"{synonym_system.individual_cost=}\n")
      stream.write(f"{synonym_system.weighted_individual_cost=:0.2f}\n")
      stream.write(f"{synonym_system.signature_cost=:0.2f}\n")
      for size in synonym_system.variation:
        msg = " ".join(
          [f"{size}", f"{synonym_system.variation_probs[size]:0.4f}:"] +
          [
            syn.signature_to_string(s, add_one=False)
            for s in synonym_system.variation[size]
          ]
        )
        stream.write(f"{msg}\n")
      if EXPLORE_UPDATES.value == "drastic":
        morph.drastic_reset_signatures(agent.morphology, thresh=THRESH.value)
      elif EXPLORE_UPDATES.value == "tree":
        if (
            EXPLORE_UPDATES_SWITCH.value > 0 and
            int(output_file_idx) >= EXPLORE_UPDATES_SWITCH.value
        ):
          morph.drastic_reset_signatures(agent.morphology, thresh=THRESH.value)
        else:
          path = (
            f"{OUTPUT_BASE.value}/agent_{agent.idx}_{output_file_idx}_sigs.tsv"
          )
          morph.tree_based_prediction(
            agent.morphology,
            prob=MIN_PROB_FOR_SLOT.value,
            path=path,
          )
      logging.info(f"Creating summary image for {agent}")
      image = synonym_system.summary_image(prob_sort=True)
      image_file = f"agent_{agent.idx:02d}"
      image.save(f"{imagedir}/{image_file}.png")
      images.append(image)
  return images


def run_simulation():
  msg = f"stem_template={STEM_TEMPLATE.value}, "
  msg += f"stem_other_templates={STEM_OTHER_TEMPLATES.value}"
  logging.info(msg)
  stems = Lexicon(
    template=TEMPLATES[STEM_TEMPLATE.value],
    other_templates=[TEMPLATES[t] for t in STEM_OTHER_TEMPLATES.value],
  )
  affixes = Lexicon(
    TEMPLATES[AFFIX_TEMPLATE.value],
    length_balance=True,
  )
  if RULES.value:
    rule_bundles = [
      [phonrules.RULES[r] for r in RULES.value],
    ]
  else:
    rule_bundles = [
      rl.CONSERVATIVE_1,
      rl.CONSERVATIVE_2,
      rl.RADICAL_1,
      rl.RADICAL_2,
      rl.FRONTING_APOCOPE_FORTITION,
    ]
  population = ag.create_population_with_grammar(
    stems,
    affixes,
    rule_bundles,
    num_stems=NUM_STEMS.value,
    num_affixes=NUM_AFFIXES.value,
    affix_list=AFFIX_LIST.value,
    num_agents=NUM_AGENTS.value,
    num_dialects=NUM_DIALECTS.value,
    probability_of_acceptance=PROBABILITY_OF_ACCEPTANCE.value,
    dialect_different_stems=DIALECT_DIFFERENT_STEMS.value,
    dialect_different_affixes=DIALECT_DIFFERENT_AFFIXES.value,
    scale_free=SCALE_FREE.value,
    agent_is_dialect=True,
    split_affix_list_among_agents=SPLIT_AFFIX_LIST_AMONG_AGENTS.value,
  )
  top_stem_probs = population.agents[0].morphology.stem_probabilities[:10]
  logging.info(f"{top_stem_probs=}")
  percentage_forms = (
    population.agents[0].morphology.threshold_slots(MIN_PROB_FOR_SLOT.value)
  )
  msg = (
    f"Population of forms above {MIN_PROB_FOR_SLOT.value}: {percentage_forms}"
  )
  logging.info(msg)
  idx = "00"
  indices = [idx]
  image_dirs = [f"images_{idx}"]
  image_sets = [run_population(population, f"{idx}", image_dirs[0])]
  for i in range(1, NUM_ITER.value + 1):
    population.converse()
    idx = f"{i:02d}"
    image_dir = f"images_{idx}"
    indices.append(idx)
    image_dirs.append(image_dir)
    image_sets.append(
      run_population(
        population,
        f"{idx}",
        image_dir,
      ),
    )
  logging.info("Writing summary image tables.")
  height = max(
    [max([image.height for image in image_set]) for image_set in image_sets],
  )
  all_images = []
  for idx, image_dir, image_set in zip(indices, image_dirs, image_sets):
    image_table = syn.summary_image_table(image_set, height=height)
    image_table.save(f"{OUTPUT_BASE.value}/{image_dir}/all_agents_{idx}.png")
    all_images.append(image_table)
  all_images[0].save(
    f"{OUTPUT_BASE.value}/all_agents.gif",
    save_all=True,
    append_images=all_images[1:],
    optimize=False,
    duration=1000,
    loop=0,
  )


def main(unused_argv):
  try:
    os.makedirs(OUTPUT_BASE.value)
  except FileExistsError:
    pass
  run_simulation()


if __name__ == "__main__":
  app.run(main)
