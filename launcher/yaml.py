import json
import os
import sys

from jinja2 import Template
from typing import Sequence, Tuple


DATA_DIR = "outputs"
STEM_TEMPLATE = "S_CVCVCj"
AFFIX_TEMPLATE = "S_VC"
DIALECT_DIFFERENT_STEMS = 20
DIALECT_DIFFERENT_AFFIXES = 0
NUMBER_OF_DIALECTS = 4
ITERATIONS = 250

RULES = [
  ["Fronting", "Fortition"],
  ["Deaccent", "IambicReversal", "ReduceVowel"],
  ["LatinVowelAssimilation", "VowelDeletion"],
]

SEEDS = [42]  #[198, 392, 423]
NETWORK_TYPE = ["scale_free", "log_normal", "erdos_renyi", "complete"]
ADOPTION_POLICY = ["bernoulli", "degree", "cumulative"]
ADOPTION_PROB = 0.05
FORM_IS_TARGET = [True, False]
CASCADE_AGENT_SELECTION = [
  "random",
  "component",
  "all",
  "degree_high",
  "degree_low",
]
COMPRESSION = [False, True]
COMPRESSION_START = 30
ALLOW_ALL_INITIAL_RULES = True
NUMBER_OF_STEMS = 500
NUMBER_OF_AFFIXES = 6
NUMBER_OF_AGENTS = 10
UTTERANCE_LENGTH = 100
CREATE_DENDROGRAMS = True
# Marks a configuration as high or low productivity when it comes to generating
# variation:
PRODUCTIVITY = "NA"
COMPRESSION_THRESH = 0.6
COMPRESSION_WEIGHTED = False
COMPRESSION_METHOD = "drastic"
COMPRESSION_PARADIGM_THRESH = 0.0
# If positive, split the population in twain at this step.
SPLIT_STEP = -1

YAML_TEMPLATE = Template(

"""
seed: {{ seed }}

language:
  stems:
    count: {{ number_of_stems }}
    template: {{ stem_template }}
    other_templates: []
  affixes:
    count: {{ number_of_affixes }}
    template: {{ affix_template }}
    explicit_list: []
    split_among_agents: false
  dialect_different_stems: {{ dialect_different_stems }}
  dialect_different_affixes: {{ dialect_different_affixes }}
  dialects: {{ number_of_dialects }}
  phonology:
    rules: {{ rules }}

agent:
  adoption_policy:
    method: {{ adoption_policy }}
    stem_form_is_target: {{ form_is_target }}
    affix_form_is_target: false
    p: {{ adoption_prob }}

  lexicon_update:
    steps:
      - induction:
          method: tree
          params:
            prob: 0.00003
            criterion: log_loss
      - compression:
          method: {{ compression_method }}
          params:
{% if compression_method == "snap_to_shape" %}
            r: 0.2
{% endif %}
            thresh: {{ compression_thresh }}
            weighted: {{ compression_weighted }}
            paradigm_thresh: {{ compression_paradigm_thresh }}
    schedule:
      k: {{ compression_start }}
      repeat: false  # switch once after k
      stages:
        - run: ["induction"]
{% if compression %}
        - run: ["compression"]
{% endif %}

population:
  num_agents: {{ number_of_agents }}
  utterance_length: {{ utterance_length }}
  network:
    kind: {{ network_type }}
  cache_params:
    dir: "{{ cache_dir }}"

simulation:
  iterations: {{ iterations }}
{% if cascade_events or split_event %}
  events:
{% endif %}
{% if cascade_events %}
{{ cascade_events }}
{% endif %}
{% if split_event %}
{{ split_event }}
{% endif %}

output:
  log_frequency: 10

  data_dir: "{{ data_dir }}"
  overwrite_output_dir: true

  agent_stats:
    detailed_stats: true
    lexicons: true
    signatures: true
    images: true

  pop_stats:
    write_timeseries: true
    morph_frames: true
    signature_prevalence: true
    network_frames: true
    fixed_scales:
      "entropy":
        vmin: 0.0
        vmax: 2.0
      "complexity":
        vmin: 0.0
        vmax: 2.0

  summary_stats:
    finalise_plots: true
    gifs:
      build_during_run: false
      build_at_end: true
""".strip("\n")

)

CASCADE_EVENT = Template(

"""
    - tick: {{ tick }}
      type: "cascade"
      params:
        cascade_rules: {{ cascade_rules }}
        agent_selection: {{ agent_selection }}
        selection_params:
          fraction: 0.3
        cumulative: true
        seed: {{ cascade_seed }}
""".strip("\n")

)

SPLIT_EVENT = Template(

"""
    - tick: {{ tick }}
      type: "split"
      params:
        num_components: 2
        within_kind: keep
        partition_method: preserve_structure
        seed: 101

""".strip("\n")

)

SCRIPT = Template(

"""

#!/bin/bash
echo "Experiment: {{ idx }}"
echo "YAML: {{ yaml_path }}"
echo "Productivity: {{ productivity }}"
python3 run.py {{ yaml_path }}
if [[ $? == 0 ]]
  then
  echo SUCCESS: Experiment {{ idx}}
  {{ dendrogram }}
  else
  echo FAILURE: Experiment {{ idx}}
fi

""".strip()
)


def make_cascade_events(
    rules: Sequence[Sequence["str"]],
    agent_selection: str,
    cascade_seed: int,
    tick_step: int,
) -> str:
  events = []
  for i, subrules in enumerate(rules):
    subrules = json.dumps(subrules)
    event = CASCADE_EVENT.render(
      tick=(i + 1) * tick_step,
      cascade_rules=subrules,
      agent_selection=agent_selection,
      cascade_seed=cascade_seed,
    )
    events.append(event)
  return "\n".join(events)


def make_split_event() -> str:
  if SPLIT_STEP > -1:
    return SPLIT_EVENT.render(tick=SPLIT_STEP)
  return ""


def _flatten_rules(rules: Sequence[Sequence["str"]]) -> Sequence[str]:
  new_rules = []
  for bundle in rules:
    for rule in bundle:
      new_rules.append(rule)
  return new_rules


def construct_yamls_and_scripts(idx: int=0) -> Tuple[Sequence[str], str]:
  tick_step = 20
  flat_rules = _flatten_rules(RULES)
  script_dir = f"{DATA_DIR}/scripts"
  os.makedirs(script_dir, exist_ok=True)
  scripts = []
  for seed in SEEDS:
    for network_type in NETWORK_TYPE:
      for adoption_policy in ADOPTION_POLICY:
        for form_is_target in FORM_IS_TARGET:
          for compression in COMPRESSION:
            # With cascade
            rules = []
            cascade_events_list = []
            for cascade_agent_selection in CASCADE_AGENT_SELECTION:
              cascade_events = make_cascade_events(
                rules=RULES,
                agent_selection=cascade_agent_selection,
                cascade_seed=seed,
                tick_step=tick_step,
              )
              cascade_events_list.append(
                (cascade_agent_selection, cascade_events, []),
              )
            if ALLOW_ALL_INITIAL_RULES:
              cascade_events_list.append(("no_cascade", "", flat_rules))
            for cascade_agent_selection, cascade_events, rules in cascade_events_list:
              rule_type = "initial" if rules else "cascade"
              split_pop = f"_split_pop_{SPLIT_STEP}" if SPLIT_STEP > -1 else ""
              data_dir = f"{DATA_DIR}/seed.{seed}{split_pop}"
              data_dir = f"{data_dir}/nettype.{network_type}"
              data_dir = f"{data_dir}/adopt.{adoption_policy}"
              data_dir = f"{data_dir}/adoption_prob.{ADOPTION_PROB}"
              data_dir = f"{data_dir}/utterance_length.{UTTERANCE_LENGTH}"
              data_dir = f"{data_dir}/form_is_target.{form_is_target}"
              comp = (
                f"compression.{compression}_{COMPRESSION_THRESH}_"
                f"{COMPRESSION_WEIGHTED}_{COMPRESSION_START}_"
                f"{COMPRESSION_METHOD}_{COMPRESSION_PARADIGM_THRESH}"
              )
              data_dir = f"{data_dir}/{comp}"
              data_dir = f"{data_dir}/rule_type.{rule_type}"
              data_dir = f"{data_dir}/cas.{cascade_agent_selection}"
              os.makedirs(data_dir, exist_ok=True)
              yaml_path = f"{data_dir}/experiment.yml"
              yaml = YAML_TEMPLATE.render(
                seed=seed,
                stem_template=STEM_TEMPLATE,
                affix_template=AFFIX_TEMPLATE,
                dialect_different_stems=DIALECT_DIFFERENT_STEMS,
                dialect_different_affixes=DIALECT_DIFFERENT_AFFIXES,
                number_of_dialects=NUMBER_OF_DIALECTS,
                number_of_agents=NUMBER_OF_AGENTS,
                utterance_length=UTTERANCE_LENGTH,
                number_of_stems=NUMBER_OF_STEMS,
                number_of_affixes=NUMBER_OF_AFFIXES,
                network_type=network_type,
                iterations=ITERATIONS,
                rules=rules,
                adoption_policy=adoption_policy,
                adoption_prob=ADOPTION_PROB,
                form_is_target=str(form_is_target).lower(),
                compression=compression,
                compression_start=COMPRESSION_START,
                compression_thresh=COMPRESSION_THRESH,
                compression_weighted=COMPRESSION_WEIGHTED,
                compression_paradigm_thresh=COMPRESSION_PARADIGM_THRESH,
                compression_method=COMPRESSION_METHOD,
                cascade_events=cascade_events,
                data_dir=data_dir,
                cache_dir=f"{data_dir}/cache",
                split_event=make_split_event(),
              )
              with open(yaml_path, "w") as s:
                s.write(f"{yaml}\n")
              dendrogram = ""
              if CREATE_DENDROGRAMS:
                lexicon_path = yaml_path.replace(
                  "experiment.yml",
                  "agent_stats/lexicons",
                )
                lexicon_path = f"data/{lexicon_path}"
                dendrogram = (
                  "python3 analysis/dendrogram.py --levenshtein "
                  f"--lexicondir={lexicon_path} --ytop=450"
                )
              script = SCRIPT.render(
                yaml_path=yaml_path,
                dendrogram=dendrogram,
                idx=idx,
                productivity=PRODUCTIVITY,
              )
              exec_script = f"{script_dir}/run_{idx:04d}.sh"
              with open(exec_script, "w") as s:
                s.write(f"{script}\n")
              os.chmod(exec_script, 0o755)
              scripts.append(f"{exec_script}")
              idx += 1
  return scripts, script_dir
