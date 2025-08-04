"""
Simulation driver (“model”).

* builds Population from a config
* builds an activation Scheduler
* runs `.step()` on each agent for `ticks` iterations
"""
from __future__ import annotations
from typing import List
import importlib

import pandas as pd

from core.population import Population
from core.scheduler import make_scheduler, PhasedScheduler
from core.metrics import artifacts
from core.config import SimulationConfig


# ─── core model ─────────────────────────────────────────────────────────── #

class Simulation:
    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.population: Population = Population.from_config(cfg.population)

        scheduler_kwargs = {}
        if cfg.scheduler.kind in ["phased", "phases"]:
            scheduler_kwargs["comm_order"] = cfg.scheduler.comm_order
            scheduler_kwargs["ext_order"] = cfg.scheduler.ext_order
            
        self.scheduler = make_scheduler(
            cfg.scheduler.kind,
            len(self.population),
            seed=cfg.scheduler.seed,
            **scheduler_kwargs
        )

        print("initializing simulation")

    # single tick
    def step(self, t: int) -> None:
        print(f"step {t}")
        if isinstance(self.scheduler, PhasedScheduler):
            # Communication phase: all agents communicate
            for idx in self.scheduler.get_communication_order():
                self.population.agents[idx].communicate()
            
            # Extension phase: all agents extend
            for idx in self.scheduler.get_extension_order():
                self.population.agents[idx].extend()
        else:
            # Standard single-phase scheduling
            for idx in self.scheduler.order():
                self.population.agents[idx].step()
                
        # Generate output files directly like preliminary system
        artifacts(self.population, t)

    # full run
    def run(self) -> pd.DataFrame:
        artifacts(self.population, 0)     # snapshot before talking
        for t in range(1, self.cfg.ticks + 1):
            self.step(t)
        return 