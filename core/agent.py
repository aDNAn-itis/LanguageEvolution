import core.forms.morphology as morph

from copy import deepcopy
from typing import Optional, List
from collections import Counter

from core.adoption import make_policy as make_adoption
from core.contact import make_policy as make_contact
from core.compression import make_policy as make_compress
from core.induction import make_policy as make_induce


class LexiconUpdatePipeline:
    """Stateful, per-agent lexicon update pipeline.

    - steps: ordered list of (operation, callable)
    - schedule: {k: int, repeat: bool, stages: [{run: [operations]}]}
    - counter: number of times the pipeline has been invoked
    """

    def __init__(
        self,
        steps: list[dict],
        schedule: dict,
    ):
        update_steps = []
        for entry in steps:
            if "compression" in entry:
                spec = dict(entry["compression"])
                method = spec.get("method")
                params = dict(spec.get("params", {}))
                cfg_in = {"method": method, **params} if method else params
                update_steps.append(("compression", make_compress(cfg_in)))
            elif "induction" in entry:
                spec = dict(entry["induction"])
                method = spec.get("method")
                params = dict(spec.get("params", {}))
                cfg_in = {"method": method, **params} if method else params
                update_steps.append(("induction", make_induce(cfg_in)))
            else:
                raise ValueError(f"Unknown step type: {entry}")
        self.steps = update_steps
        self.k = int(schedule.get("k", 0))
        self.stages = list(schedule.get("stages", []) or [])
        self.repeat = bool(schedule.get("repeat", True))
        self.counter = 0

    def _current_stage_index(self) -> Optional[int]:
        if not self.stages or self.k <= 0:
            return None
        if self.repeat:
            return (self.counter // self.k) % len(self.stages)
        # switch-once
        return 0 if self.counter < self.k else min(1, len(self.stages) - 1)

    def current_operations(self) -> List[str]:
        idx = self._current_stage_index()
        if idx is None:
            return [op for op, _ in self.steps]
        chosen = self.stages[idx]
        return list(chosen.get("run", [])) if isinstance(chosen, dict) else []

    def __call__(self, morphology) -> bool:
        ops = set(self.current_operations())
        use_filter = bool(self.stages) and self.k > 0
        changed = False
        for op, fn in self.steps:
            if use_filter and op not in ops:
                continue
            if fn(morphology):
                changed = True
        self.counter += 1
        return changed

    def reset(self, step: int = 0) -> None:
        self.counter = int(step)


class Agent:
    """Individual language user with a morphology and interaction policies.

    An Agent owns a ``Morphology`` (grammar) and participates in a social
    network via bidirectional connections. It communicates with neighbors using a
    configurable contact policy, adopts heard forms via an adoption policy, and
    updates its lexicon/morphology through a configurable lexicon update pipeline
    (compression/induction steps with optional staged schedules).

    Parameters
    ----------
    idx : int
        Unique identifier for the agent within a population.
    morphology : core.forms.morphology.Morphology
        Initial morphology; deep-copied so each agent can diverge independently.
    utterance_length : int
        Number of samples produced per communication turn.
    adoption_params : dict
        Configuration for the adoption policy (listener-side update when hearing
        forms). Passed to ``core.adoption.make_policy``.
    lexicon_update_params : dict
        Configuration for ``LexiconUpdatePipeline`` (sequence and schedule of
        compression/induction operations).
    contact_policy_params : dict, default {"method": "broadcast"}
        Configuration for selecting interlocutors during communication. Passed to
        ``core.contact.make_policy``.

    Attributes
    ----------
    idx : int
        Agent identifier.
    morphology : core.forms.morphology.Morphology
        The agent's grammar and lexicon state.
    other_agents : list[Agent]
        Neighboring agents in the social network (bidirectional connections).
    utterance_length : int
        Number of forms to produce per turn in ``communicate``.
    adoption_policy : Callable
        Listener-side function implementing adoption behavior; may expose an
        optional ``finalize`` method for buffered updates.
    lexicon_update : LexiconUpdatePipeline
        Callable pipeline that applies extension operations to the morphology.
    contact_policy : Callable
        Function selecting communication partners from ``other_agents``.

    Behavior
    --------
    - ``connect(other)``: bidirectionally links two agents (no self/duplicates).
    - ``communicate()``: selects partners, generates forms, partners hear and may
      adopt into their morphologies.
    - ``hear(...)``: enqueue-only listener; records received utterances.
    - ``adopt_heard()``: apply adoption logic to queued utterances.
    - ``extend()`` / ``extend_morphology()``: applies lexicon update pipeline;
      returns True if morphology changed.
    - ``step()``: combined communication + adoption finalize + extension.

    Notes
    -----
    Instances are stateful and side-effectful: communication and extension can
    mutate the internal morphology. The class is intentionally lightweight; most
    behavior is delegated to injected policy objects.
    """

    def __init__(
        self,
        idx: int,
        morphology: morph.Morphology,
        utterance_length: int,
        adoption_params: dict,
        lexicon_update_params: dict,
        contact_policy_params: dict = {"method": "broadcast"},
    ) -> None:
        # Deep-copy so each agent can diverge.
        self.idx = idx
        self.morphology = deepcopy(morphology)
        self.dialect_idx = int(self.morphology.origin_dialect_idx)
        self.other_agents = []
        self.utterance_length = utterance_length
        self.adoption_policy = make_adoption(adoption_params)
        self.lexicon_update = LexiconUpdatePipeline(**lexicon_update_params)
        self.contact_policy = make_contact(contact_policy_params)
        # Inbox for synchronous adoption policies: key = (sender_id, stem, slot, form) -> weight
        self.inbox: Counter[tuple[int, int, int, str]] = Counter()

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
        Queue-only listener: record received token for later adoption.

        Returns True to indicate the message was queued.
        """
        key = (
            int(getattr(speaker, "idx", -1)),
            int(stem_index),
            int(affix_index),
            str(form),
        )
        self.inbox[key] += 1
        return True

    def produce_messages(
        self, partners: list["Agent"]
    ) -> list[tuple[int, int, int, int, str]]:
        """Produce messages for given partners without side effects.

        Returns a list of (sender_id, receiver_id, stem_idx, affix_idx, form).
        """
        messages: list[tuple[int, int, int, int, str]] = []
        if not partners:
            return messages
        forms = self.morphology.random_generation(self.utterance_length)
        for partner in partners:
            for stem_idx, aff_idx, form in forms:
                messages.append(
                    (self.idx, partner.idx, int(stem_idx), int(aff_idx), str(form))
                )
        return messages

    def adopt_heard(self) -> bool:
        """Apply adoption using any queued tokens according to the policy.

        Returns True if any changes occurred.
        """
        return bool(self.adoption_policy(listener=self))

    def extend_morphology(self) -> bool:
        """
        Apply the configured ExtensionStrategy.

        Returns
        -------
        bool
            True if *any* change was made to the morphology.
        """
        return self.lexicon_update(self.morphology)

    def step(self) -> None:
        """
        One conversational tick for *this* agent.
        Combined communication + extension for backward compatibility.
        """
        self.communicate()
        self.adopt_heard()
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
            return

        for s_id, r_id, stem_idx, aff_idx, form in self.produce_messages(partners):
            partner = next((a for a in self.other_agents if a.idx == r_id), None)
            if partner is None:
                continue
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

    def clear_inbox(self) -> None:
        self.inbox.clear()
