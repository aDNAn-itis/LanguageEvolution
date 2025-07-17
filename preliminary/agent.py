# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Agent model."""

import random
import phonrules
import utils

import lexicon as lex
import morphology as morph
import pynini as py

from absl import logging
from collections import defaultdict
from copy import deepcopy
from typing import Dict, Sequence


class Agent:
  """Simple agent model, with grammar."""
  def __init__(self, morphology: morph.Morphology, idx: int):
    self.morphology = morphology
    self.other_agents = []
    self.idx = idx

  def __repr__(self) -> str:
    others = [a.idx for a in self.other_agents]
    return f"<Agent {self.idx} ({self.morphology.cascade}): {others}>"


class Population:
  """A population of agents.

  `probability_of_acceptance` means the probability that if an agent says a form
  the other agent will accept it and replace their own form with it.
  """
  def __init__(
      self,
      morphology: morph.Morphology,
      pop: int=100,
      probability_of_acceptance: float=0.01,
      utterance_length: int=100,
      scale_free: bool=True,
  ):
    self.pop = pop
    self.probability_of_acceptance = probability_of_acceptance
    self.utterance_length = utterance_length
    self.agents = [
      Agent(morphology=deepcopy(morphology), idx=i)
      for i in range(pop)
    ]
    if scale_free:
      dist = utils.zipf(n=pop)
    else:
      dist = utils.log_normal(n=pop)

    def _disconnected(self):
      for agent in self.agents:
        if not agent.other_agents:
          return True
      return False

    def _populate(self):
      for i in range(pop):
        agent = self.agents[i]
        prob = dist[i]
        if not agent.other_agents:
          for j in range(pop):
            if j == i:
              continue
            other_agent = self.agents[j]
            if random.random() < prob:
              agent.other_agents.append(other_agent)
              other_agent.other_agents.append(agent)

    while _disconnected(self):
      _populate(self)

  def converse(self):
    for agent in self.agents:
      for other in agent.other_agents:
        forms = agent.morphology.random_generation(self.utterance_length)
        for (si, ai, form) in forms:
          other_form = other.morphology.get_form(si, ai)
          if (
              form != other_form and
              random.random() < self.probability_of_acceptance
          ):
            stem_change = False
            other_stem = other.morphology.stem_list[si]
            this_stem = agent.morphology.stem_list[si]
            if other_stem != this_stem:
              stem_change = True
            msg = (
              f"'{form}' ({si}, {ai}) transferred from {agent} to {other} "
              f"replacing '{other_form}' ({this_stem}, {other_stem}, {stem_change=})"
            )
            other.morphology.set_form(
              si,
              ai,
              form,
              record_transfer=True,
              stem_change=stem_change,
            )
            logging.info(msg)


  def compute_system_rewards(self) -> Dict[str, float]:
    """Computes the system rewards.

    From the morphologies:
     - Number of paradigms.
     - Number of stem alternate patterns.
     - Phonetic distance between forms.
     - Articulatory ease.

    For the population
     - To what extent agents agree on forms.

    Returns:
      A dictionary with the reward components.
    """
    reward = defaultdict(float)
    for agent in self.agents:
      agent_reward = agent.morphology.compute_system_rewards()
      for k in agent_reward:
        reward[k] += agent_reward[k]

    disagr = 0
    for i in range(len(self.agents) - 1):
      i_forms = self.agents[i].morphology.all_forms()
      for j in range(i + 1, len(self.agents)):
        j_forms = self.agents[j].morphology.all_forms()
        for f1, f2 in zip(i_forms, j_forms):
          disagr += 0 if f1 == f2 else 1

    reward["clashing_forms"] = -disagr
    reward["total"] = sum(reward.values())
    return reward


def create_population_with_grammar(
    stems: lex.Lexicon,
    affixes: lex.Lexicon,
    rule_bundles: Sequence[Sequence[phonrules.Rule]],
    affix_list: Sequence[str] = [],
    num_stems: int=1000,
    num_affixes: int=10,
    num_agents: int=100,
    num_dialects: int=3,
    probability_of_acceptance: float=0.01,
    utterance_length: int=100,
    dialect_different_stems: int=0,
    dialect_different_affixes: int=0,
    scale_free: bool=True,
    agent_is_dialect: bool=False,
    split_affix_list_among_agents: bool=False,
) -> Population:
  """Creates a population with a grammar and a set of dialects.

  Dialects are defined by the phonological rules involved.

  Args:
    stems: a Lexicon.
    affixes: a Lexicon.
    rule_bundles: a sequence of possible phonological rule bundles.
    affix_list: a list of affixes, overriding affixes and num_affixes.
    num_stems: number of stems to produce.
    num_affixes: number of affixes to produce.
    num_agents: number of agents.
    num_dialects: number of dialects.
    probability_of_acceptance: probability that the other agent will accept
      this agent's form when it utters it.
    utterance_length: length of an "utterance".
    dialect_different_stems: if > 0, generate this many different stems for each
      of the num_dialects dialects.
    dialect_different_affixes: if > 0, generate this many different affixes for
      each of the num_dialects dialects.
    scale_free: Create a scale-free network (otherwise log-normal).
    agent_is_dialect: Treat each dialect as an agent.
    split_affix_list_among_agents: If affix_list is provided, then
      if this is True, the affix_list is assumed to be divided evenly
      among the agents.
  Returns:
    A Population.
  """
  if agent_is_dialect:
    msg = f"{agent_is_dialect=} and {num_agents} != {num_dialects}"
    assert num_agents == num_dialects, msg
  num_rule_bundles = len(rule_bundles)
  if num_dialects > num_rule_bundles:
    rule_bundles += [rule_bundles[-1]] * (num_dialects - num_rule_bundles)
  stem_list = stems.random(num_stems)
  agent_affix_lists = []
  if affix_list:
    logging.info("Since affix list is set, --dialect_different_affixes -> 0")
    dialect_different_affixes = 0
    if split_affix_list_among_agents:
      msg = f"{len(affix_list)=} is not evenly divisible by {num_agents=}"
      assert len(affix_list) % num_agents == 0, msg
      nslots = len(affix_list) // num_agents
      k = 0
      while k < len(affix_list):
        agent_affix_lists.append(affix_list[k:k + nslots])
        k += nslots
      affix_list = agent_affix_lists[0]
      msg =  (
        f"Divided affix list into {len(agent_affix_lists)} sets "
        f"of {len(affix_list)} each."
      )
      logging.info(msg)
  else:
    affix_list = affixes.random(num_affixes)
  slot_frequencies = lex.gen_relative_frequencies(affix_list)
  morphology = morph.Morphology(
    stem_list=stem_list,
    affix_list=affix_list,
    cascade=phonrules.Cascade(*[]),
    slot_frequencies=slot_frequencies,
  )
  population = Population(
    morphology=morphology,
    pop=num_agents,
    probability_of_acceptance=probability_of_acceptance,
    utterance_length=utterance_length,
    scale_free=scale_free,
  )
  random.shuffle(rule_bundles)
  dialects = []
  dialect_stems = []
  dialect_affixes = []

  stem_indices = list(range(len(stem_list)))
  affix_indices = list(range(len(affix_list)))
  for i in range(num_dialects):
    dialects.append(phonrules.Cascade(*rule_bundles[i]))
    if dialect_different_stems > 0:
      updated_stems = stems.random(dialect_different_stems)
      new_stems = stem_list[::]
      for stem in updated_stems:
        if stem in new_stems:  # Do not allow for duplicate stems.
          logging.info(f"Skipping adding duplicate stem '{stem}'")
          continue
        idx = random.choice(stem_indices)
        new_stems[idx] = stem
      dialect_stems.append(new_stems)
    if dialect_different_affixes > 0:
      updated_affixes = affixes.random(dialect_different_affixes)
      new_affixes = affix_list[::]
      for affix in updated_affixes:
        idx = random.choice(affix_indices)
        new_affixes[idx] = affix
      dialect_affixes.append(new_affixes)
  for i, agent in enumerate(population.agents):
    if agent_is_dialect:
      idx = i
    else:
      idx = random.randint(0, len(dialects) - 1)
    cascade = dialects[idx]
    if dialect_stems:
      new_stems = dialect_stems[idx]
      agent.morphology.set_stem_list(new_stems)
    if dialect_affixes:
      new_affixes = dialect_affixes[idx]
      agent.morphology.set_affix_list(new_affixes)
    elif agent_affix_lists:
      agent.morphology.set_affix_list(agent_affix_lists[i])
    agent.morphology.set_cascade(cascade)
    logging.info(agent)
  return population
