"""End-to-end seed reproducibility test for the Simulation.

Runs a very small simulation multiple times with the same global seed and
asserts the final languages (all agents' morphologies) are identical.
"""

import json
import hashlib
import random
import numpy as np
from absl import logging
from absl.testing import absltest

import core.simulation as sim_mod
from core.simulation import Simulation


class _NoopCollector:
    """Minimal collector to avoid I/O and heavy metric computation in tests."""

    def __init__(self, **kwargs):
        self.ticks = []

    def report_tick(self, population, tick: int):
        # Intentionally do not compute metrics or write files
        self.ticks.append(int(tick))

    def finalise_reports(self):
        pass


def _final_language_fingerprint(sim: Simulation) -> str:
    """Return a deterministic hash of all agents' morphologies."""
    payload = [ag.morphology.to_serializable() for ag in sim.population.agents]
    s = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class SimulationSeedReproTester(absltest.TestCase):
    def setUp(self):
        super().setUp()
        # Patch DataCollector to avoid file system writes and heavy work
        self._orig_collector = sim_mod.DataCollector
        sim_mod.DataCollector = _NoopCollector

    def tearDown(self):
        sim_mod.DataCollector = self._orig_collector
        super().tearDown()

    def _build_small_cfg(self) -> dict:
        return dict(
            iterations=5,
            scheduler_params={"kind": "sync", "seed": 0},
            events={},
            collector_params={
                "log_frequency": 1,
                "data_dir": "",
                "overwrite_output_dir": False,
                "agent_stats": {},
                "pop_stats": {},
                "summary_stats": {},
            },
            population_params={
                "num_agents": 6,
                "utterance_length": 2,
                "agent_params": {
                    # ensure agents share forms
                    "adoption_params": {"method": "bernoulli", "p": 1.0},
                    "lexicon_update_params": {"steps": [], "schedule": {"k": 0}},
                    "contact_policy_params": {"method": "broadcast"},
                },
                "network_params": {
                    "kind": "erdos_renyi",
                    "kind_params": {"p": 0.5},
                    "num_components": 1,
                },
                "language_params": {
                    "stems": {"template": "CVC", "other_templates": [], "count": 20},
                    "affixes": {"template": "VC", "count": 3},
                    "phonology": {"rules": []},
                    # injecting some variance in the agent morphologies
                    "dialects": 2,
                    "dialect_different_stems": 5,
                    "dialect_different_affixes": 0,
                },
                "cache_params": {"enabled": False},
                "seed": 123,
            },
        )

    def _run_once(self, global_seed: int) -> str:
        random.seed(global_seed)
        np.random.seed(global_seed)
        cfg = self._build_small_cfg()
        sim = Simulation(**cfg)
        sim.run()
        return _final_language_fingerprint(sim)

    def test_seed_reproducibility_over_multiple_runs(self):
        logging.info("test_seed_reproducibility_over_multiple_runs()")
        seed = 1729
        fingerprints = [self._run_once(seed) for _ in range(3)]
        # All fingerprints must match the first one
        self.assertTrue(all(fp == fingerprints[0] for fp in fingerprints))

        seed = 1234
        fingerprints = [self._run_once(seed) for _ in range(3)]
        # All fingerprints must match the first one
        self.assertTrue(all(fp == fingerprints[0] for fp in fingerprints))


if __name__ == "__main__":
    absltest.main()


