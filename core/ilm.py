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
        mentor_weights: Optional[List[float]] = None,
        **kwargs,
    ) -> None:
        sources = [mentor]
        if mentors and len(mentors) > 0:
            sources = mentors

        if len(sources) == 1:
            learner.morphology = deepcopy(sources[0].morphology)
            return

        weights: Optional[List[float]] = None
        if mentor_weights and len(mentor_weights) == len(sources):
            safe_weights = [max(0.0, float(w)) for w in mentor_weights]
            if sum(safe_weights) > 0.0:
                weights = safe_weights

        def choose_donor() -> Agent:
            if weights is not None:
                return self._rng.choices(sources, weights=weights, k=1)[0]
            return self._rng.choice(sources)

        base = deepcopy(sources[0].morphology)
        nstems = len(base.stem_list)
        nslots = len(base.affix_list)

        if self._mix == "per_paradigm":
            for si in range(nstems):
                donor = choose_donor()
                base_stem = base.stem_list[si]
                donor_forms = []
                for ai in range(nslots):
                    donor_forms.append(donor.morphology.get_form(si, ai))
                base.word_forms[base_stem].set_forms(
                    donor_forms, reset_signature=True
                )
        else:
            for si in range(nstems):
                base_stem = base.stem_list[si]
                for ai in range(nslots):
                    donor = choose_donor()
                    form = donor.morphology.get_form(si, ai)
                    base.word_forms[base_stem].set_form(
                        ai, form, reset_signature=True
                    )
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
