import core.forms.morphology as morph

from copy import deepcopy
from collections import Counter

from core.adoption import make_policy as make_adoption
from core.contact import make_policy as make_contact
from core.compression import make_policy as make_compress


class Agent:
    """Individual language user with a morphology and interaction policies.

    An Agent owns a ``Morphology`` (grammar) and participates in a social
    network via bidirectional connections. It communicates with neighbors using a
    configurable contact policy, adopts heard forms via an adoption policy, and
    updates its lexicon/morphology through a configurable compression policy
    (e.g., snap-to-shape, drastic simplify).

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
    compression_params : dict
        Configuration passed to ``core.compression.make_policy`` describing the
        per-step compression behavior. Must include a ``method`` key.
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
    compression_policy : Callable
        Callable compression policy applied to the morphology every tick.
    contact_policy : Callable
        Function selecting communication partners from ``other_agents``.

    Behavior
    --------
    - ``connect(other)``: bidirectionally links two agents (no self/duplicates).
    - ``communicate()``: selects partners, generates forms, partners hear and may
      adopt into their morphologies.
    - ``hear(...)``: enqueue-only listener; records received utterances.
    - ``adopt_heard()``: apply adoption logic to queued utterances.
    - ``compress()``: applies the compression policy; returns True if morphology
      changed.
    - ``step()``: combined communication + adoption finalize + compression.

    Notes
    -----
    Instances are stateful and side-effectful: communication and compression can
    mutate the internal morphology. The class is intentionally lightweight; most
    behavior is delegated to injected policy objects.
    """

    def __init__(
        self,
        idx: int,
        morphology: morph.Morphology,
        utterance_length: int,
        adoption_params: dict,
        compression_params: dict,
        compression_interval: int = 1,
        compression_start: int = 0,
        contact_policy_params: dict = {"method": "broadcast"},
        unique_utterances_per_partner: bool = False,
    ) -> None:
        # Deep-copy so each agent can diverge.
        self.idx = idx
        self.morphology = deepcopy(morphology)
        self.dialect_idx = int(self.morphology.origin_dialect_idx)
        self.other_agents = []
        self.utterance_length = utterance_length
        self.adoption_policy = make_adoption(adoption_params)
        compression_params["agent_idx"] = self.idx
        self.compression_policy = make_compress(compression_params)
        self.compression_interval = max(1, int(compression_interval or 1))
        self.compression_start = max(0, int(compression_start or 0))
        self._compression_tick = 0
        self.contact_policy = make_contact(contact_policy_params)
        self.unique_utterances_per_partner = unique_utterances_per_partner
        # Inbox for synchronous adoption policies: key = (sender_id, stem, slot, form) -> weight
        self.inbox: Counter[tuple[int, int, int, str]] = Counter()
        self._adoption_stats = {
            "novel_candidates": 0,
            "seen_candidates": 0,
            "novel_adopted": 0,
            "seen_adopted": 0,
            "novel_p_eff_sum": 0.0,
            "seen_p_eff_sum": 0.0,
        }
        self._init_seen_forms()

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
        if not self.unique_utterances_per_partner:
            forms = self.morphology.random_generation(self.utterance_length)
        for partner in partners:
            if self.unique_utterances_per_partner:
                forms = self.morphology.random_generation(self.utterance_length)
            for stem_idx, aff_idx, form in forms:
                messages.append(
                    (self.idx, partner.idx, int(stem_idx), int(aff_idx), str(form))
                )
        return messages

    def adopt_heard(self) -> bool:
        """Apply adoption using any queued tokens according to the policy.

        Returns True if any changes occurred.
        """
        changed = bool(self.adoption_policy(listener=self))
        # If adoption mutated morphology in a way that can propagate beyond the heard
        # cell (e.g., stem_form_is_target / affix_form_is_target), mark the resulting
        # current inventory as "seen".
        if changed:
            self.mark_current_forms_seen()
        return changed

    def compress(self) -> bool:
        """
        Apply the configured compression policy.

        Returns
        -------
        bool
            True if *any* change was made to the morphology.
        """
        return self.compression_policy(self.morphology, self._compression_tick)

    def _compression_due(self) -> bool:
        if self._compression_tick < self.compression_start:
            return False
        offset = self._compression_tick - self.compression_start
        return offset % self.compression_interval == 0

    def perform_scheduled_compression(self) -> bool:
        """Apply compression if due for this tick, then advance the internal counter."""
        changed = False
        if self._compression_due():
            changed = self.compress()
            if changed:
                self.mark_current_forms_seen()
        self._compression_tick += 1
        return changed

    def step(self) -> None:
        """
        One conversational tick for *this* agent (communicate → adopt → compress).
        """
        self.communicate()
        self.adopt_heard()
        self.perform_scheduled_compression()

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

    def random_generation(self, n: int = 100):
        """Generate *n* random (stem_idx, affix_idx, form) triples."""
        return self.morphology.random_generation(n)

    def compute_morphology_statistics(self):
        """Return whatever metrics Morphology computes for this agent."""
        return self.morphology.compute_morphology_statistics()

    def clear_inbox(self) -> None:
        self.inbox.clear()

    def record_adoption_stats(
        self, *, is_novel: bool, adopted: bool, p_eff: float
    ) -> None:
        """Accumulate per-tick Bernoulli adoption stats (novel vs seen)."""
        stats = self._adoption_stats
        if is_novel:
            stats["novel_candidates"] += 1
            stats["novel_p_eff_sum"] += float(p_eff)
            if adopted:
                stats["novel_adopted"] += 1
        else:
            stats["seen_candidates"] += 1
            stats["seen_p_eff_sum"] += float(p_eff)
            if adopted:
                stats["seen_adopted"] += 1

    def pop_adoption_stats(self) -> dict:
        """Return and reset the accumulated Bernoulli adoption stats."""
        stats = dict(self._adoption_stats)
        self._adoption_stats = {
            "novel_candidates": 0,
            "seen_candidates": 0,
            "novel_adopted": 0,
            "seen_adopted": 0,
            "novel_p_eff_sum": 0.0,
            "seen_p_eff_sum": 0.0,
        }
        return stats

    def _init_seen_forms(self) -> None:
        "Initialize `seen_forms` recording which forms have been seen by the agnet."
        self.seen_forms = set()
        self.mark_current_forms_seen()

    def mark_current_forms_seen(self) -> None:
        "Add the agent's current (stem, slot, form) inventory to `seen_forms`."
        seen = self.seen_forms
        m = self.morphology
        for stem_id, stem in enumerate(m.stem_list):
            forms = m.word_forms[stem].forms
            for slot_id, form in enumerate(forms):
                seen.add((int(stem_id), int(slot_id), str(form)))
