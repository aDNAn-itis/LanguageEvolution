"""Agent model."""

import core.forms.morphology as morph

from copy import deepcopy
from typing import Optional

from core.adoption import AdoptionPolicy, BernoulliAdoption
from core.extension import ExtensionPolicy, DrasticSimplify
from core.contact import ContactPolicy, RandomContact


class Agent:
    """Simple agent model, with grammar."""
    def __init__(self, morphology: morph.Morphology, idx: int, adoption_policy: Optional[AdoptionPolicy] = None, extension_policy: Optional[ExtensionPolicy] = None, contact_policy: Optional[ContactPolicy] = None, utterance_length: int = 1):
        # Deep-copy so each agent can diverge.
        self.morphology = deepcopy(morphology)
        self.other_agents = []
        self.idx = idx
        self.component: int = 0
        self.adoption_policy = adoption_policy or BernoulliAdoption(p=0.01)
        self.extension_policy = extension_policy or DrasticSimplify()
        self.contact_policy = contact_policy or RandomContact()
        self.utterance_length = utterance_length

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
        Combined communication + extension for backward compatibility.
        """
        self.communicate()
        self.extend()

    def communicate(self) -> None:
        """
        Communication phase: talk to selected partners.

        1. Choose a set of interlocutors via `contact_policy`.
        2. Generate `utterance_length` random forms to share.
        3. Partners hear and may adopt.
        """
        partners = self.contact_policy(self.other_agents)

        if not partners:
            return  # isolated or strategy returned empty

        # Generate forms to communicate (configurable length)
        forms = self.morphology.random_generation(self.utterance_length)

        for partner in partners:
            for stem_idx, aff_idx, form in forms:
                partner.hear(
                    speaker=self,
                    stem_index=stem_idx,
                    affix_index=aff_idx,
                    form=form,
                )

    def extend(self) -> bool:
        """
        Extension phase: apply extension policy.
        Returns True if morphology changed.
        """
        return self.extend_morphology()


    def random_generation(self, n: int = 100):
        """Generate *n* random (stem_idx, affix_idx, form) triples."""
        return self.morphology.random_generation(n)

    def compute_morphology_statistics(self):
        """Return whatever metrics Morphology computes for this agent."""
        return self.morphology.compute_morphology_statistics()