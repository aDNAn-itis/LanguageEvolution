"""
Simulation driver (“model”).

* builds Population from a config
* builds an activation Scheduler
* runs `.step()` on each agent for `ticks` iterations
* records metrics each tick into a pandas DataFrame
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Callable
import importlib

import pandas as pd

from population import Population, PopulationConfig   # your existing module
from scheduler import make_scheduler
from metrics import MetricCollector, MetricFn


# ─── config helpers ─────────────────────────────────────────────────────── #

@dataclass
class SchedulerConfig:
    kind: str = "sequential"   # seq | random
    seed: int | None = None

@dataclass
class SimulationConfig:
    population: PopulationConfig
    ticks: int = 10
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    metric_fns: List[str] = field(default_factory=list)   # dotted import paths


def _resolve_functions(names: List[str]) -> List[MetricFn]:
    """Turn dotted strings into callables."""
    out: List[MetricFn] = []
    for dotted in names:
        mod, fn = dotted.rsplit(".", 1)
        out.append(getattr(importlib.import_module(mod), fn))
    return out


# ─── core model ─────────────────────────────────────────────────────────── #

class Simulation:
    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.population: Population = Population.from_config(cfg.population)

        self.scheduler = make_scheduler(
            cfg.scheduler.kind,
            len(self.population),
            seed=cfg.scheduler.seed,
        )

        metric_fns = _resolve_functions(cfg.metric_fns)
        self.metrics = MetricCollector(metric_fns)

    # single tick
    def step(self, t: int) -> None:
        for idx in self.scheduler.order():
            self.population.agents[idx].step()
        self.metrics.collect(self.population, t)

    # full run
    def run(self) -> pd.DataFrame:
        self.metrics.collect(self.population, 0)      # snapshot before talking
        for t in range(1, self.cfg.ticks + 1):
            self.step(t)
        return self.metrics.dataframe()