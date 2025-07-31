"""Plotting helpers for the Language Evolution project.

This module wraps the heavy-duty image creation code in
`core.morphology.synonyms` so that the rest of the codebase can call
simple, high-level helper functions without needing to know about the
implementation details of the synonym-system visualiser.

The preliminary implementation (see `preliminary/synonyms.py`) exposed
three core utilities that the old simulation driver relied on:

1. `SynonymSystem.summary_image()` – create a per-agent image showing
   the distribution of stem alternants across paradigm slots.
2. `summary_image_table()` – tile a list of such images into a single
   PNG for easier inspection.
3. Minor wrappers that dumped those images to disk.

Those first two features are still implemented – and much improved – in
`core.morphology.synonyms`.  Here we simply provide a façade that makes
it easy for callers (metrics modules, notebooks, etc.) to generate the
same visuals with one-liners.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image

from core.morphology import synonyms as _syn
from core.agent import Agent
from core.population import Population

__all__ = [
    "agent_synonym_image",
    "population_image_table",
    "save_agent_images",
]


def agent_synonym_image(agent: Agent, *, prob_sort: bool = True) -> Image.Image:
    """Return a PIL.Image visualising *agent*'s morphology.

    It delegates to `agent.morphology.create_synonym_system().summary_image()`
    which produces exactly the same picture as in the preliminary
    implementation.
    """
    synsys = agent.morphology.create_synonym_system()
    return synsys.summary_image(prob_sort=prob_sort)


def population_image_table(
    population: Population,
    *,
    border: int = 10,
    ncol: int = 5,
    prob_sort: bool = True,
) -> Image.Image:
    """Stack per-agent images for *population* into a tiled table."""

    images = [agent_synonym_image(a, prob_sort=prob_sort) for a in population.agents]
    height = max(im.height for im in images) if images else 0
    return _syn.summary_image_table(images, border=border, ncol=ncol, height=height)


def save_agent_images(
    population: Population,
    outdir: str | Path,
    *,
    prob_sort: bool = True,
) -> Sequence[Path]:
    """Generate and save one image per agent, returning a list of paths."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for agent in population.agents:
        img = agent_synonym_image(agent, prob_sort=prob_sort)
        path = outdir / f"agent_{agent.idx:02d}.png"
        img.save(path)
        paths.append(path)
    return paths

