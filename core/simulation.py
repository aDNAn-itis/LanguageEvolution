"""
Simulation driver (“model”).

* builds Population from a config
* builds an activation Scheduler
* runs `.step()` on each agent for `ticks` iterations
"""
from core.population import Population
from core.scheduler import make_scheduler, PhasedScheduler
from core.metrics import report_tick, finalize_reports, DataCollector
from core.config import SimulationConfig
from pathlib import Path
import shutil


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

        # Output manager
        self.collector = DataCollector(cfg.output, cfg.data_dir)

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
                
        # Generate outputs via collector
        self.collector.report_tick(self.population, t)

    # full run
    def run(self):
        # Optionally clear output directory before starting a new run
        if self.cfg.overwrite_output_dir:
            base = Path("data")
            p = Path(self.cfg.data_dir)
            resolved = p if p.is_absolute() or str(p).startswith(str(base)) else base / p
            if resolved.exists() and resolved.is_dir():
                shutil.rmtree(resolved)
        # snapshot before talking
        self.collector.report_tick(self.population, 0)
        for t in range(1, self.cfg.ticks + 1):
            self.step(t)
        # Post-run summaries
        self.collector.finalize()
        return 