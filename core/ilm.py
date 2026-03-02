import random
from copy import deepcopy
from typing import List, Optional

from core.agent import Agent


class LearnerFunction:
    """Base learner: copy mentor's morphology into the learner.

    Default behavior is intentionally simple and robust: deep-copy the
    mentor's morphology so learners start with a complete grammar.
    """

    def __call__(
        self,
        mentor: Agent,
        learner: Agent,
        *,
        mentors: Optional[List[Agent]] = None,
        **kwargs,
    ) -> None:
        learner.morphology = deepcopy(mentor.morphology)


class RandomFromKLearner(LearnerFunction):
    """Mix morphology from k mentors.

    When ``mentors`` is provided and non-empty, builds a mixed morphology.
    Otherwise falls back to copying ``mentor``.

    Works with mentorship.max_path_distance: when that is set, the mentors list
    is pre-filtered to nodes within path distance of the learner's anchor, so
    contributions from distant mentors are suppressed.

    mix: "per_form" (default) – for each (stem, affix) cell, pick one mentor
         at random and copy that form.
         "per_paradigm" – for each stem/lexeme, pick one mentor at random and
         copy that mentor's entire paradigm (all affix forms for that stem).
    """

    def __init__(
        self,
        *,
        seed: Optional[int] = None,
        mix: str = "per_form",
        **kwargs,
    ) -> None:
        self._rng = random.Random(seed)
        self._mix = str(mix).lower() if mix else "per_form"

    def __call__(
        self,
        mentor: Agent,
        learner: Agent,
        *,
        mentors: Optional[List[Agent]] = None,
        **kwargs,
    ) -> None:
        sources = [mentor]
        if mentors and len(mentors) > 0:
            sources = mentors

        if len(sources) == 1:
            learner.morphology = deepcopy(sources[0].morphology)
            return

        base = deepcopy(sources[0].morphology)
        if self._mix == "per_paradigm":
            for stem in base.word_forms:
                donor = self._rng.choice(sources)
                donor_wf = donor.morphology.word_forms[stem]
                base.word_forms[stem].set_forms(
                    list(donor_wf.forms), reset_signature=True
                )
        else:
            for stem in base.word_forms:
                for ai in range(len(base.word_forms[stem].forms)):
                    donor = self._rng.choice(sources)
                    form = donor.morphology.word_forms[stem].forms[ai]
                    base.word_forms[stem].set_form(ai, form, reset_signature=True)
        base._compute_signatures_and_paradigms()
        learner.morphology = base


_POLICY_REGISTRY: dict[str, type] = {
    "base": LearnerFunction,
    "random_from_k": RandomFromKLearner,
}


def make_learner(cfg: dict) -> LearnerFunction:
    """Factory for learner functions.

    Parameters
    ----------
    cfg : dict
        Optional configuration. Recognized keys: ``method`` (str),
        ``seed`` (int), ``mix`` ("per_form" | "per_paradigm", for random_from_k).
        Methods: ``base``, ``random_from_k``.
    """
    cfg = deepcopy(cfg)
    method = cfg.pop("method", None)
    if not method:
        cls = _POLICY_REGISTRY["base"]
    else:
        cls = _POLICY_REGISTRY[method]
    return cls(**cfg)
