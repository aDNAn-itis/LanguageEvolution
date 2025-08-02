"""Metric helpers for collecting time-series data from a simulation."""
from __future__ import annotations

from typing import Callable, Dict, List, Any

import pandas as pd

try:
    # Type alias for forward references without circular import issues.
    from core.population import Population  # noqa: F401 (used in type hints)
except ImportError:  # during type-checking / stub generation
    Population = "Population"  # type: ignore


__all__ = ["MetricFn", "MetricCollector"]

# --------------------------------------------------------------------- #

MetricFn = Callable[["Population", int], Dict[str, float]]


class MetricCollector:
    """Collect named scalar metrics once per tick.

    Each *metric function* must accept `(population, tick)` and return either a
    single-key dict or a multi-key dict mapping metric names to float values.
    """

    def __init__(self, metric_fns: List[MetricFn]):
        self.metric_fns = metric_fns
        self._rows: List[Dict[str, float]] = []

    # ----------------------------------------------------------------- #
    # public API
    # ----------------------------------------------------------------- #

    def collect(self, population: "Population", tick: int) -> None:
        """Call all metric functions and store one data-row for *tick*."""
        row: Dict[str, float] = {"tick": float(tick)}
        for fn in self.metric_fns:
            row.update(fn(population, tick))
        self._rows.append(row)

    # convenience – convert to pandas when the user asks for the data
    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows)