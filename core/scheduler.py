"""
Activation-order helpers.

A Scheduler decides the *order* in which agents’ `step()` methods are called
inside one tick.  It does **not** choose partners (that’s handled by each
agent’s `contact_policy`).
"""
from __future__ import annotations
import random, abc
from typing import List, Optional

class Scheduler(abc.ABC):
    def __init__(self, n: int, seed: Optional[int] = None):
        self._indices = list(range(n))
        self._rng = random.Random(seed)

    @abc.abstractmethod
    def order(self) -> List[int]: ...

class SequentialScheduler(Scheduler):
    def order(self) -> List[int]:
        return self._indices.copy()

class RandomScheduler(Scheduler):
    def order(self) -> List[int]:
        out = self._indices.copy()
        self._rng.shuffle(out)
        return out

def make_scheduler(kind: str, n: int, seed: Optional[int] = None) -> Scheduler:
    kind = kind.lower()
    if kind in {"seq", "sequential"}: return SequentialScheduler(n, seed)
    if kind in {"rand", "random"}:    return RandomScheduler(n, seed)
    raise ValueError(f"Unknown scheduler kind: {kind}")