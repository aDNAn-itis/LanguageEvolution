from __future__ import annotations

import logging
import random
from typing import Dict, List, Sequence

import core.network as net
import core.utils as utils
from core.adoption import AdoptionPolicy
from core.agent import Agent
import core.morphology.morphology as morph


class Population:
    """A population of agents connected through a social graph."""

    def __init__(
        self,
        base_morphology: morph.Morphology,
        num_agents: int = 4,
        probability_of_acceptance: float = 0.01,
        utterance_length: int = 100,
        network_kind: str = "scale_free",
        cascades: Sequence[morph.phonrules.Cascade] | None = None,
    ) -> None:
        self.pop = num_agents
        self.utterance_length = utterance_length
        self.agents: List[Agent] = [Agent(base_morphology, idx=i) for i in range(num_agents)]
        self.adoption_policy = AdoptionPolicy(probability_of_acceptance)

        # Assign phonological cascades (dialects)
        if cascades:
            for i, agent in enumerate(self.agents):
                cascade = cascades[i % len(cascades)]
                agent.morphology.set_cascade(cascade)

        # Build network and wire agents
        neighbor_lists = net.build_neighbor_lists(num_agents, kind=network_kind)
        for i, neigh in enumerate(neighbor_lists):
            for j in neigh:
                self.agents[i].connect(self.agents[j])

    # ------------------------------------------------------------------
    # Interaction loop
    # ------------------------------------------------------------------
    def converse(self):
        """Iterate over speaker/listener pairs once and allow adoption."""
        for speaker in self.agents:
            for listener in speaker.other_agents:
                # speaker utters N forms
                forms = speaker.random_generation(self.utterance_length)
                for stem_index, affix_index, form in forms:
                    self.adoption_policy.maybe_adopt(
                        speaker,
                        listener,
                        stem_index,
                        affix_index,
                        form,
                    )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def compute_system_rewards(self) -> Dict[str, float]:
        """Aggregate rewards across all agents."""
        reward: Dict[str, float] = {}
        for agent in self.agents:
            agent_reward = agent.compute_system_rewards()
            for k, v in agent_reward.items():
                reward[k] = reward.get(k, 0.0) + v

        # Inter-agent disagreement: count differing forms across paradigms.
        disagr = 0
        for i in range(len(self.agents) - 1):
            forms_i = self.agents[i].morphology.all_forms()
            for j in range(i + 1, len(self.agents)):
                forms_j = self.agents[j].morphology.all_forms()
                for f1, f2 in zip(forms_i, forms_j):
                    disagr += 0 if f1 == f2 else 1
        reward["clashing_forms"] = -disagr
        reward["total"] = sum(reward.values())
        return reward

