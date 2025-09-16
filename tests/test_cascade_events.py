#!/usr/bin/env python3
"""
Tests for phonological cascade events system.
"""

import tempfile

from absl import logging
from absl.testing import absltest

from core.population import Population
from core.phonology.phonrules import RULES


class TestCascadeEvents(absltest.TestCase):
    """Test cascade event functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Create a minimal population for testing
        self.population_params = {
            "num_agents": 5,
            "utterance_length": 10,
            "agent_params": {
                "adoption_params": {"method": "bernoulli", "p": 0.1},
                "lexicon_update_params": {
                    "steps": [{"compression": {"method": "drastic"}}],
                    "schedule": {"k": 0},
                },
            },
            "network_params": {"kind": "complete"},
            "language_params": {
                "stems": {"template": "CVC", "count": 10},
                "affixes": {"template": "VC", "count": 3},
                "phonology": {"rules": []},
                "dialects": 1,
                "dialect_different_stems": 0,
                "dialect_different_affixes": 0,
            },
            "seed": 42,
        }

    def test_introduce_cascade_basic(self):
        """Test basic cascade introduction."""
        logging.info("test_introduce_cascade_basic()")
        pop = Population(**self.population_params)

        # Test introducing a simple cascade
        pop.introduce_cascade(
            cascade_rules=["DelSchwa"], agent_selection="all", cumulative=False
        )

        # Check that all agents have the new cascade
        for agent in pop.agents:
            print(agent.morphology.cascade.rule_names)
            self.assertIsNotNone(agent.morphology.cascade)
            self.assertIn("DelSchwa", agent.morphology.cascade.rule_names)

    def test_introduce_cascade_cumulative(self):
        """Test cumulative cascade introduction."""
        logging.info("test_introduce_cascade_cumulative()")
        pop = Population(**self.population_params)

        for name, rule in RULES.items():
            print(f"  {name}: {rule}")
        # First, introduce a basic cascade
        pop.introduce_cascade(
            cascade_rules=["Fronting"], agent_selection="all", cumulative=False
        )

        # Then add more rules cumulatively
        pop.introduce_cascade(
            cascade_rules=["NasalAssimilation"], agent_selection="all", cumulative=True
        )

        # Check that agents have both rules
        for agent in pop.agents:
            rule_names = agent.morphology.cascade.rule_names
            self.assertIn("Fronting", rule_names)
            self.assertIn("NasalAssimilation", rule_names)
            self.assertEqual(len(rule_names), 2)

    def test_introduce_cascade_random_selection(self):
        """Test random agent selection for cascade introduction."""
        logging.info("test_introduce_cascade_random_selection()")
        pop = Population(**self.population_params)

        # Introduce cascade to random 60% of agents
        pop.introduce_cascade(
            cascade_rules=["Fronting"],
            agent_selection="random",
            selection_params={"fraction": 0.6},
            seed=123,  # Fixed seed for reproducibility
        )

        # Count agents with the new cascade
        agents_with_cascade = 0
        for agent in pop.agents:
            if (
                agent.morphology.cascade
                and "Fronting" in agent.morphology.cascade.rule_names
            ):
                agents_with_cascade += 1

        # Should have approximately 60% (3 out of 5 agents)
        self.assertGreaterEqual(agents_with_cascade, 2)
        self.assertLessEqual(agents_with_cascade, 4)

    def test_introduce_cascade_degree_selection(self):
        """Test degree-based agent selection."""
        logging.info("test_introduce_cascade_degree_selection()")
        pop = Population(**self.population_params)

        # In a complete graph, all agents have the same degree
        # So degree_high and degree_low should select the same agents
        pop.introduce_cascade(
            cascade_rules=["Fronting"],
            agent_selection="degree_high",
            selection_params={"fraction": 0.4},
            seed=123,
        )

        # Count agents with the new cascade
        agents_with_cascade = 0
        for agent in pop.agents:
            if (
                agent.morphology.cascade
                and "Fronting" in agent.morphology.cascade.rule_names
            ):
                agents_with_cascade += 1

        # Should have 2 out of 5 agents (40%)
        self.assertEqual(agents_with_cascade, 2)

    def test_introduce_cascade_invalid_rule(self):
        """Test handling of invalid rule names."""
        logging.info("test_introduce_cascade_invalid_rule()")
        pop = Population(**self.population_params)

        # Try to introduce a non-existent rule
        pop.introduce_cascade(
            cascade_rules=["NonExistentRule"], agent_selection="all", cumulative=False
        )

        # Should not crash, and agents should have no cascade
        for agent in pop.agents:
            # Agents should still have their original morphology
            self.assertIsNotNone(agent.morphology)

    def test_introduce_cascade_empty_rules(self):
        """Test handling of empty rule list."""
        logging.info("test_introduce_cascade_empty_rules()")
        pop = Population(**self.population_params)

        # Try to introduce empty cascade
        pop.introduce_cascade(cascade_rules=[], agent_selection="all", cumulative=False)

        # Should not crash
        self.assertEqual(len(pop.agents), 5)

    def test_introduce_cascade_component_selection(self):
        """Test component-based agent selection."""
        logging.info("test_introduce_cascade_component_selection()")
        pop = Population(**self.population_params)

        # In a complete graph, all agents are in component 0
        pop.introduce_cascade(
            cascade_rules=["VoicingAssimilation"],
            agent_selection="component",
            selection_params={"component_id": 0},
            cumulative=False,
        )

        # All agents should have the cascade
        for agent in pop.agents:
            self.assertIsNotNone(agent.morphology.cascade)
            self.assertIn("VoicingAssimilation", agent.morphology.cascade.rule_names)

    def test_cascade_event_in_simulation(self):
        """Test cascade events in a simulation context."""
        logging.info("test_cascade_event_in_simulation()")
        from core.simulation import Simulation

        events = {
            1: [
                {
                    "type": "cascade",
                    "params": {
                        "cascade_rules": ["VoicingAssimilation"],
                        "agent_selection": "all",
                        "cumulative": False,
                    },
                }
            ]
        }

        # Create a minimal simulation
        sim = Simulation(
            iterations=2,
            scheduler_params={"kind": "sync"},
            events=events,
            collector_params={
                "log_frequency": 1,
                "data_dir": tempfile.mkdtemp(),
                "overwrite_output_dir": True,
                "agent_stats": {"detailed_stats": False},
                "pop_stats": {"write_timeseries": False},
                "summary_stats": {"finalise_plots": False},
            },
            population_params=self.population_params,
        )

        # Run one step to trigger the event
        sim.step(1)

        # Check that agents have the cascade
        for agent in sim.population.agents:
            self.assertIsNotNone(agent.morphology.cascade)
            self.assertIn("VoicingAssimilation", agent.morphology.cascade.rule_names)


if __name__ == "__main__":
    absltest.main()
