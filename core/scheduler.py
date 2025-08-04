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

class PhasedScheduler(Scheduler):
    """
    Scheduler that separates communication and extension into distinct phases.
    All agents communicate first, then all agents extend.
    This matches the preliminary simulation behavior.
    """
    def __init__(self, n: int, seed: Optional[int] = None, comm_order: str = "sequential", ext_order: str = "sequential"):
        super().__init__(n, seed)
        self.comm_order = comm_order
        self.ext_order = ext_order
        
    def order(self) -> List[int]:
        # This method isn't used for PhasedScheduler
        # Instead, call get_communication_order() and get_extension_order()
        return self._indices.copy()
    
    def get_communication_order(self) -> List[int]:
        """Get the order for communication phase."""
        if self.comm_order == "random":
            out = self._indices.copy()
            self._rng.shuffle(out)
            return out
        return self._indices.copy()
    
    def get_extension_order(self) -> List[int]:
        """Get the order for extension phase."""
        if self.ext_order == "random":
            out = self._indices.copy()
            self._rng.shuffle(out) 
            return out
        return self._indices.copy()

def make_scheduler(kind: str, n: int, seed: Optional[int] = None, **kwargs) -> Scheduler:
    kind = kind.lower()
    if kind in {"seq", "sequential"}: return SequentialScheduler(n, seed)
    if kind in {"rand", "random"}:    return RandomScheduler(n, seed)
    if kind in {"phased", "phases"}:  return PhasedScheduler(n, seed, **kwargs)
    raise ValueError(f"Unknown scheduler kind: {kind}")