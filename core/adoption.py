import random
from typing import Protocol
from copy import deepcopy

class AdoptionPolicy(Protocol):
    """
    A callable object deciding whether the *listener* adopts *form*.
    """

    def __call__(
        self,
        *,
        speaker: "Agent",
        listener: "Agent",
        stem_index: int,
        affix_index: int,
        form: str,
    ) -> bool: ...

class BernoulliAdoption(AdoptionPolicy):
    """Listener adopts with a fixed probability (status quo behaviour)."""

    def __init__(self, p: float = 0.01) -> None:
        self.p = p

    def __call__(self, *, speaker, listener, stem_index, affix_index, form) -> bool:
        # short-circuit if nothing would change
        if form == listener.morphology.get_form(stem_index, affix_index):
            return False

        if random.random() >= self.p:
            return False

        # adopt
        stem_change = (
            listener.morphology.stem_list[stem_index]
            != speaker.morphology.stem_list[stem_index]
        )
        listener.morphology.set_form(
            stem_index,
            affix_index,
            form,
            record_transfer=True,
            stem_change=stem_change,
        )
        return True

class DegreeAdoption(AdoptionPolicy):
    """Listener adopts with a probability that is proportional to the degree of the speaker."""

    def __init__(self, p: float = 0.01) -> None:
        self.p = p

    def __call__(self, *, speaker, listener, stem_index, affix_index, form) -> bool:
        # short-circuit if nothing would change
        if form == listener.morphology.get_form(stem_index, affix_index):
            return False

        if random.random() >= self.p:
            return False

        # adopt
        stem_change = (
            listener.morphology.stem_list[stem_index]
            != speaker.morphology.stem_list[stem_index]
        )
        listener.morphology.set_form(
            stem_index,
            affix_index,
            form,
            record_transfer=True,
            stem_change=stem_change,
        )
        return True

_POLICY_REGISTRY: dict[str, type[AdoptionPolicy]] = {
    "bernoulli"   : BernoulliAdoption,       
    "degree"      : DegreeAdoption,
}


def make_policy(cfg: dict) -> AdoptionPolicy:
    """
    cfg example:
      {"method": "bernoulli", "p": 0.05}
    """
    cfg = deepcopy(cfg)          # don’t mutate caller’s dict
    try:
        method = cfg.pop("method")   
        cls = _POLICY_REGISTRY[method]
    except KeyError as e:
        raise ValueError(
            f"Unknown adoption policy '{method}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        ) from e
    return cls(**cfg)            # remaining keys become __init__ kwargs
