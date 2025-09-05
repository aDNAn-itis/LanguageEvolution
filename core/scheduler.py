import random, abc
from typing import Optional, Dict, Any


class Scheduler(abc.ABC):
    """Produces a per-tick execution plan for emit/update/refine.

    plan_step returns a plain dict with keys:
      - emit_groups: List[List[int]] agent id batches (each batch can run, then move on)
      - update_mode: "barrier" | "inline"
      - refine_order: List[int] order to run extension/refinement
    """

    def __init__(self, n: int, seed: Optional[int] = None):
        self._indices = list(range(n))
        self._rng = random.Random(seed)

    @abc.abstractmethod
    def plan_step(self, t: int) -> Dict[str, Any]: ...


class JacobiScheduler(Scheduler):
    """All agents emit; adoption barrier; then refine for all."""

    def __init__(self, n: int, seed: Optional[int] = None, order: str = "sequential"):
        super().__init__(n, seed)
        self._order = str(order).lower()

    def plan_step(self, t: int) -> Dict[str, Any]:
        if self._order == "random":
            order = self._indices.copy()
            self._rng.shuffle(order)
        else:
            order = self._indices.copy()
        return {
            "emit_groups": [order],
            "update_mode": "barrier",
            "refine_order": order,
        }


class GaussSeidelScheduler(Scheduler):
    """Single-agent groups with inline adoption after each group."""

    def __init__(self, n: int, seed: Optional[int] = None, randomize: bool = False):
        super().__init__(n, seed)
        self._randomize = bool(randomize)

    def plan_step(self, t: int) -> Dict[str, Any]:
        order = self._indices.copy()
        if self._randomize:
            self._rng.shuffle(order)
        groups = [[i] for i in order]
        return {
            "emit_groups": groups,
            "update_mode": "inline",
            "refine_order": order,
        }


def make_scheduler(
    kind: str, n: int, seed: Optional[int] = None, **kwargs
) -> Scheduler:
    kind = str(kind).lower()
    if kind in {"jacobi", "sync", "barrier"}:
        return JacobiScheduler(n, seed, order=kwargs.get("order", "sequential"))
    if kind in {"gs", "gauss_seidel"}:
        return GaussSeidelScheduler(n, seed, randomize=False)
    if kind in {"rand_gs", "randomized_gs"}:
        return GaussSeidelScheduler(n, seed, randomize=True)
    raise ValueError(f"Unknown scheduler kind: {kind}")
