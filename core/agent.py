"""Agent model."""

import core.morphology.morphology as morph

from copy import deepcopy

from core.adoption import AdoptionPolicy, BernoulliAdoption
from core.extension import ExtensionPolicy, TreeBasedExtensionPolicy


class Agent:
    """Simple agent model, with grammar."""
    def __init__(self, morphology: morph.Morphology, idx: int, adoption_policy: AdoptionPolicy | None = None, extension_policy: ExtensionPolicy | None = None):
        # Deep-copy so each agent can diverge.
        self.morphology = deepcopy(morphology)
        self.other_agents = []
        self.idx = idx
        self.adoption_policy = adoption_policy or BernoulliAdoption(p=0.01)
        self.extension_policy = extension_policy or TreeBasedExtensionPolicy()
        self.contact_policy = contact_policy or BernoulliContactPolicy()

    def __repr__(self) -> str:
        others = [a.idx for a in self.other_agents]
        return f"<Agent {self.idx} ({self.morphology.cascade}): {others}>"


    def connect(self, other: "Agent") -> None:
        """Bidirectionally connect *self* and *other* (no duplicates)."""
        if other is self:
            return
        if other not in self.other_agents:
            self.other_agents.append(other)
            other.other_agents.append(self)

    def speak(self, stem_index: int, affix_index: int) -> str:
        """Return the form this agent would utter for (stem_index, affix_index)."""
        return self.morphology.get_form(stem_index, affix_index)

    def hear(
        self,
        *,
        speaker: "Agent",
        stem_index: int,
        affix_index: int,
        form: str,
    ) -> bool:
        """
        Listener-side wrapper.  Returns True iff adoption happened.
        """
        return self.adoption_policy(
            speaker=speaker,
            listener=self,
            stem_index=stem_index,
            affix_index=affix_index,
            form=form,
        )


    def extend_morphology(self) -> bool:
        """
        Apply the configured ExtensionStrategy.

        Returns
        -------
        bool
            True if *any* change was made to the morphology.
        """
        return self.extension_policy(self.morphology)


    def step(self) -> None:
        """
        One conversational tick for *this* agent.

        1. Choose a set of interlocutors via `contact_strategy`.
        2. For each partner pick a random (stem, affix) pair to utter.
        3. Partner hears and may adopt.
        4. Optionally extend morphology after talking.
        """
        partners = self.contact_strategy(self.other_agents)

        if not partners:
            return  # isolated or strategy returned empty

        # pick one random form to re-use with *all* partners this tick
        stem_idx, aff_idx, form = self.morphology.random_generation(1)[0]

        for partner in partners:
            partner.hear(
                speaker=self,
                stem_index=stem_idx,
                affix_index=aff_idx,
                form=form,
            )

        # chance to innovate after the conversation
        self.extend_morphology()


    def random_generation(self, n: int = 100):
        """Generate *n* random (stem_idx, affix_idx, form) triples."""
        return self.morphology.random_generation(n)

    def compute_system_rewards(self):
        """Return whatever metrics Morphology computes for this agent."""
        return self.morphology.compute_system_rewards()