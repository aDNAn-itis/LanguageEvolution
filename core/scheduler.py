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


class SyncScheduler(Scheduler):
    """All agents emit; adoption barrier; then refine for all.

    If ``randomize`` is True, the agent order is reshuffled each tick.
    If ``communication_events_per_tick`` is set, that many agents are sampled
    uniformly at random (with replacement) to communicate instead of all agents.
    """

    def __init__(self, n: int, seed: Optional[int] = None, randomize: bool = False,
                 communication_events_per_tick: Optional[int] = None):
        super().__init__(n, seed)
        self._randomize = bool(randomize)
        self._communication_events_per_tick = communication_events_per_tick

    def plan_step(self, t: int) -> Dict[str, Any]:
        if self._communication_events_per_tick is not None:
            order = self._rng.choices(self._indices, k=self._communication_events_per_tick)
        else:
            order = self._indices.copy()
            if self._randomize:
                self._rng.shuffle(order)
        return {
            "emit_groups": [order],
            "update_mode": "barrier",
            "refine_order": order,
        }


class AsyncScheduler(Scheduler):
    """Single-agent groups with inline adoption after each group."""

    def __init__(self, n: int, seed: Optional[int] = None, randomize: bool = False,
                 communication_events_per_tick: Optional[int] = None):
        super().__init__(n, seed)
        self._randomize = bool(randomize)
        self._communication_events_per_tick = communication_events_per_tick

    def plan_step(self, t: int) -> Dict[str, Any]:
        if self._communication_events_per_tick is not None:
            order = self._rng.choices(self._indices, k=self._communication_events_per_tick)
        else:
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
    kind: str, n: int, seed: Optional[int] = None, **cfg
) -> Scheduler:
    kind = str(kind).lower()
    cept = cfg.get("communication_events_per_tick")
    if kind == "sync":
        return SyncScheduler(n, seed, randomize=bool(cfg.get("randomize", False)),
                             communication_events_per_tick=cept)
    if kind == "randomized_sync":
        return SyncScheduler(n, seed, randomize=True,
                             communication_events_per_tick=cept)
    if kind == "async":
        return AsyncScheduler(n, seed, randomize=bool(cfg.get("randomize", False)),
                              communication_events_per_tick=cept)
    if kind == "randomized_async":
        return AsyncScheduler(n, seed, randomize=True,
                              communication_events_per_tick=cept)
    raise ValueError(f"Unknown scheduler kind: {kind}")
