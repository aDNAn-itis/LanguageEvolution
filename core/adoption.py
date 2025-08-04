import random
from typing import Protocol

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

_POLICY_REGISTRY: dict[str, type[AdoptionPolicy]] = {
    "bernoulli"   : BernoulliAdoption,       # drastic only
}

def make_policy(name: str = "bernoulli", kind: str = None, **kwargs) -> AdoptionPolicy:
    policy_name = kind if kind is not None else name
    try:
        cls = _POLICY_REGISTRY[policy_name]
    except KeyError as e:
        raise ValueError(
            f"Unknown adoption policy '{policy_name}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        ) from e
    return cls(**kwargs)
