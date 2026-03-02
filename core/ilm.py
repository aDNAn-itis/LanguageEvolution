import random
from copy import deepcopy
from typing import List, Optional

from core.agent import Agent


class LearnerFunction:
    """Base learner: copy parent's morphology into the child.

    Default behavior is intentionally simple and robust: deep-copy the
    parent's morphology so learners start with a complete grammar.
    """

    def __call__(
        self,
        parent: Agent,
        child: Agent,
        *,
        parents: Optional[List[Agent]] = None,
        **kwargs,
    ) -> None:
        child.morphology = deepcopy(parent.morphology)


class RandomFromKLearner(LearnerFunction):
    """Mix morphology from k parents.

    When ``parents`` is provided and non-empty, builds a mixed morphology.
    Otherwise falls back to copying ``parent``.

    mix: "per_form" (default) – for each (stem, affix) cell, pick one parent
         at random and copy that form.
         "per_paradigm" – for each stem/lexeme, pick one parent at random and
         copy that parent's entire paradigm (all affix forms for that stem).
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
        parent: Agent,
        child: Agent,
        *,
        parents: Optional[List[Agent]] = None,
        **kwargs,
    ) -> None:
        sources = [parent]
        if parents and len(parents) > 0:
            sources = parents

        if len(sources) == 1:
            child.morphology = deepcopy(sources[0].morphology)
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
        child.morphology = base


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
