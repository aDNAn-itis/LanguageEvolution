import random
from copy import deepcopy
from typing import List, Optional

from core.agent import Agent


class LearnerFunction:
    """Build learner morphology from the mentor list.

    The mentor list (from mentorship mode, k, distance suppression, etc.) is the
    candidate pool. Morphology is built automatically:
    - 1 mentor: copy
    - N>1 mentors: mix using per_form or per_paradigm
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


def make_learner(cfg: dict) -> LearnerFunction:
    """Build a learner function from config.

    Parameters
    ----------
    cfg : dict
        Recognized keys: ``mix`` ("per_form" | "per_paradigm"), ``seed`` (int).
        Morphology is built from the mentor list: 1 mentor → copy, N>1 → mix.
    """
    cfg = dict(cfg) if cfg else {}
    mix = cfg.get("mix", "per_form")
    seed = cfg.get("seed")
    return LearnerFunction(mix=mix, seed=seed)
