"""Contact‐selection policies.

A **ContactPolicy** decides *which* of an agent’s neighbours it will talk to
on the current tick **and in what order**.  The Population object keeps the
`agent.other_agents` list up-to-date; policies therefore receive *only* that
list.  This matches the call-site you mentioned:

```python
partners = self.contact_policy(self.other_agents)
```

The interface now aligns with that usage.
"""

import random
from typing import Optional, Protocol, List, Sequence
from copy import deepcopy


# --------------------------------------------------------------------------- #
# public Protocol
# --------------------------------------------------------------------------- #

class ContactPolicy(Protocol):
    """Callable deciding the partner list for *this* tick."""

    def __call__(self, neighbours: Sequence["Agent"]) -> List["Agent"]: ...

# --------------------------------------------------------------------------- #
# concrete implementations
# --------------------------------------------------------------------------- #

class BroadcastContact(ContactPolicy):
    """Talk to **every** neighbour – deterministic order (as stored)."""

    def __init__(self, *, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def __call__(self, neighbours):
        return self.rng.sample(neighbours, k=len(neighbours))


class RandomContact(ContactPolicy):
    """Choose a random non-empty subset of neighbours.

    Parameters
    ----------
    p_one : float | None
        If set, talk to **exactly one** random neighbour with probability
        *p_one*; otherwise sample a subset of random size from 1…|N|.
    seed : int | None
        Seed for the internal RNG (reproducibility).
    shuffle : bool, default True
        Shuffle the returned partner list before returning.
    """

    def __init__(self, *, p_one: Optional[float] = None, seed: Optional[int] = None,
                 shuffle: bool = True):
        if p_one is not None and not (0.0 <= p_one <= 1.0):
            raise ValueError("p_one must be in [0, 1]")
        self.p_one = p_one
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __call__(self, neighbours):
        neighbours = list(neighbours)
        if not neighbours:
            return []

        if self.p_one is not None and self.rng.random() < self.p_one:
            partners = self.rng.sample(neighbours, 1)
        else:
            k = self.rng.randint(1, len(neighbours))
            partners = self.rng.sample(neighbours, k)

        if self.shuffle:
            self.rng.shuffle(partners)
        return partners


class KRandomContact(ContactPolicy):
    """Exactly *k* distinct random neighbours (or all if degree < k)."""

    def __init__(self, k: int, *, seed: Optional[int] = None, shuffle: bool = True):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __call__(self, neighbours):
        neighbours = list(neighbours)
        if not neighbours:
            return []
        partners = self.rng.sample(neighbours, k=min(self.k, len(neighbours)))
        if self.shuffle:
            self.rng.shuffle(partners)
        return partners

# --------------------------------------------------------------------------- #
# registry + factory (mirrors adoption.py pattern)
# --------------------------------------------------------------------------- #

_POLICY_REGISTRY: dict[str, type[ContactPolicy]] = {
    "broadcast": BroadcastContact,
    "random"   : RandomContact,
    "k_random" : KRandomContact,
}


def make_policy(cfg: dict) -> ContactPolicy:
    """
    cfg example:
      {"method": "broadcast"}
      {"method": "random", "p_one": 0.5}
      {"method": "k_random", "k": 3}
    """
    cfg = deepcopy(cfg)          # don’t mutate caller’s dict
    try:
        method = cfg.pop("method")   # mandatory
        cls = _POLICY_REGISTRY[method]
    except KeyError as e:
        raise ValueError(
            f"Unknown contact policy '{method}'. "
            f"Available: {list(_POLICY_REGISTRY)}"
        ) from e
    return cls(**cfg)            # remaining keys become __init__ kwargs

