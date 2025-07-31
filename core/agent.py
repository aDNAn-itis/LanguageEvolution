from __future__ import annotations

import logging
from copy import deepcopy
from typing import List, Sequence

import core.morphology.morphology as morph


class Agent:
    """Lightweight wrapper around a `Morphology` instance.

    Parameters
    ----------
    morphology : morph.Morphology
        The internal lexical/phonological state of the agent.
    idx : int
        Unique integer identifier.
    """

    def __init__(self, morphology: morph.Morphology, idx: int):
        # Each agent owns its own copy so they can diverge.
        self.morphology: morph.Morphology = deepcopy(morphology)
        self.idx: int = idx
        self.other_agents: List[Agent] = []  # Populated by Population

    # ------------------------------------------------------------------
    # Representation helpers
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # noqa: D401 (simple verb phrase okay)
        others = [a.idx for a in self.other_agents]
        return f"<Agent {self.idx} ({self.morphology.cascade}): {others}>"

    # ------------------------------------------------------------------
    # Convenience wrappers used by Population.converse()
    # ------------------------------------------------------------------
    def random_generation(self, n: int = 100):
        """Delegate to morphology.random_generation."""
        return self.morphology.random_generation(n)

    def get_form(self, stem_index: int, affix_index: int) -> str:
        return self.morphology.get_form(stem_index, affix_index)

    def set_form(self, *args, **kwargs):  # passthrough
        self.morphology.set_form(*args, **kwargs)

    # ------------------------------------------------------------------
    # Population wiring helpers
    # ------------------------------------------------------------------
    def connect(self, other: "Agent") -> None:
        """Bidirectionally connect *self* with *other*."""
        if other is self:
            return
        if other not in self.other_agents:
            self.other_agents.append(other)
        if self not in other.other_agents:
            other.other_agents.append(self)

    # ------------------------------------------------------------------
    # Metrics passthrough
    # ------------------------------------------------------------------
    def compute_system_rewards(self):
        return self.morphology.compute_system_rewards()

