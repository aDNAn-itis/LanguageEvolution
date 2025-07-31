from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
from typing import Protocol

from core.population import Population
from core import plots

__all__ = [
    "Metric",
    "LexiconDumpMetric",
    "SystemRewardMetric",
    "SynonymStatsMetric",
    "ImageDumpMetric",
    "ExtensionMetric",
]


class Metric(Protocol):
    """A logging hook executed once per scheduler step."""

    def log(self, population: Population, step: int, outdir: str) -> None: ...


# ---------------------------------------------------------------------------
# Simple text-based metrics
# ---------------------------------------------------------------------------


class LexiconDumpMetric:
    """Write each agent's lexicon to ``outdir`` every *n* steps."""

    def __init__(self, every: int = 1):
        self.every = every

    def log(self, population: Population, step: int, outdir: str) -> None:  # noqa: D401
        if step % self.every:
            return
        for agent in population.agents:
            fname = f"agent_{agent.idx:02d}_{step:02d}_lexicon.txt"
            path = os.path.join(outdir, fname)
            agent.morphology.write_lexicon(path)
        logging.debug("LexiconDumpMetric: wrote lexica for step %d", step)


class SystemRewardMetric:
    """Append system-level reward components to a TSV file."""

    def __init__(self, filename: str = "system_rewards.tsv", every: int = 1):
        self.filename = filename
        self.every = every
        self._header_written = False

    def log(self, population: Population, step: int, outdir: str) -> None:
        if step % self.every:
            return
        rewards = population.compute_system_rewards()
        path = Path(outdir) / self.filename
        with path.open("a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            if not self._header_written and path.stat().st_size == 0:
                writer.writerow(["step", *rewards.keys()])
                self._header_written = True
            writer.writerow([step, *rewards.values()])
        logging.debug("SystemRewardMetric: logged rewards for step %d", step)


class SynonymStatsMetric:
    """Dump per-agent synonym-system statistics each *n* steps.*"""

    def __init__(self, every: int = 1, filename_stub: str = "synstats"):
        self.every = every
        self.stub = filename_stub

    def log(self, population: Population, step: int, outdir: str) -> None:
        if step % self.every:
            return
        for agent in population.agents:
            syn = agent.morphology.create_synonym_system()
            stats = {
                "num_sets": syn.num_systems,
                "variation_cost": syn.variation_cost,
                "weighted_variation_cost": syn.weighted_variation_cost,
                "individual_cost": syn.individual_cost,
                "weighted_individual_cost": syn.weighted_individual_cost,
                "signature_cost": syn.signature_cost,
            }
            path = Path(outdir) / f"{self.stub}_agent_{agent.idx:02d}_{step:02d}.json"
            with path.open("w") as f:
                json.dump(stats, f, indent=2)
        logging.debug("SynonymStatsMetric: wrote stats for step %d", step)


# ---------------------------------------------------------------------------
# Extension / update metric
# ---------------------------------------------------------------------------

from core.extension import STRATEGIES as _EXT_STRATEGIES

class ExtensionMetric:
    """Apply a paradigm-extension strategy to every agent each *n* steps.*"""

    def __init__(
        self,
        method: str = "drastic",
        every: int = 1,
        **kwargs,
    ):
        if method not in _EXT_STRATEGIES:
            raise ValueError(f"Unknown extension strategy: {method}")
        self.method_name = method
        self.strategy = _EXT_STRATEGIES[method]
        self.every = every
        self.kwargs = kwargs

    def log(self, population: Population, step: int, outdir: str) -> None:
        if step % self.every:
            return
        for agent in population.agents:
            self.strategy(agent.morphology, **self.kwargs)

# ---------------------------------------------------------------------------
# Image-based metric
# ---------------------------------------------------------------------------


class ImageDumpMetric:
    """Save PNG visualisations of every agent every *n* steps."""

    def __init__(
        self,
        every: int = 10,
        make_table: bool = True,
        table_filename: str | None = None,
    ) -> None:
        self.every = every
        self.make_table = make_table
        self.table_filename = table_filename  # default computed below

    def log(self, population: Population, step: int, outdir: str) -> None:
        if step % self.every:
            return

        # Per-agent images
        images_dir = Path(outdir) / f"images_{step:02d}"
        paths = plots.save_agent_images(population, images_dir)
        logging.debug("ImageDumpMetric: saved %d images to %s", len(paths), images_dir)

        # Optional combined table
        if self.make_table and paths:
            table = plots.population_image_table(population)
            fname = self.table_filename or f"all_agents_{step:02d}.png"
            table_path = images_dir / fname
            table.save(table_path)
            logging.debug("ImageDumpMetric: saved table to %s", table_path)

