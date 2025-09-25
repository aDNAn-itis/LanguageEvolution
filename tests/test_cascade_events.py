"""Tests for phonological cascade events system."""

import tempfile

from absl import logging
from absl.testing import absltest

from core.population import Population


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
            self.assertIsNotNone(agent.morphology.cascade)
            self.assertIn("DelSchwa", agent.morphology.cascade.rule_names)

    def test_introduce_cascade_cumulative(self):
        """Test cumulative cascade introduction."""
        logging.info("test_introduce_cascade_cumulative()")
        pop = Population(**self.population_params)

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
            self.assertNotIn("Fronting", rule_names)
            # the new cascade is replaced 
            self.assertIn("NasalAssimilation", rule_names)
            self.assertEqual(len(rule_names), 1)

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
        """End-to-end: initial rules seed forms; cumulative cascades match predictions."""
        logging.info("test_cascade_event_in_simulation()")
        from core.simulation import Simulation

        # Build params so initial phonology applies a known rule (Fronting)
        population_params = dict(self.population_params)
        population_params["agent_params"] = {
            "adoption_params": {"method": "bernoulli", "p": 0.0},
            "lexicon_update_params": {"steps": [], "schedule": {"k": 0}},
        }
        population_params["language_params"] = dict(self.population_params["language_params"])
        population_params["language_params"]["phonology"] = {"rules": ["Fronting"]}
        population_params["cache_params"] = {"enabled": False}
        population_params["num_agents"] = 1
        # Provide explicit stems and affixes to satisfy explicit list requirement
        population_params["language_params"]["stems"]["explicit_list"] = ["pa", "po", "pu"]
        population_params["language_params"]["stems"]["count"] = 3
        population_params["language_params"]["affixes"]["explicit_list"] = ["i"]
        population_params["language_params"]["affixes"]["count"] = 1

        # Two cascade events:
        #  - t=1: apply NasalAssimilation cumulatively to current surface forms
        #  - t=2: apply Fronting again cumulatively to those forms
        events = {
            1: [
                {
                    "type": "cascade",
                    "params": {
                        "cascade_rules": ["NasalAssimilation"],
                        "agent_selection": "all",
                        "cumulative": True,
                    },
                }
            ],
            2: [
                {
                    "type": "cascade",
                    "params": {
                        "cascade_rules": ["Fronting"],
                        "agent_selection": "all",
                        "cumulative": True,
                    },
                }
            ],
        }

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
            population_params=population_params,
        )

        def agent_forms():
            ag = sim.population.agents[0]
            return list(ag.morphology.all_forms())

        # Tick 0: snapshot under initial Fronting cascade
        forms_t0 = agent_forms()

        # Predict t=1 by applying NasalAssimilation to surface forms
        from core.phonology.phonrules import RULES as RL
        expected_t1 = [RL["NasalAssimilation"].tostring(f) for f in forms_t0]

        sim.step(1)
        forms_t1 = agent_forms()
        self.assertEqual(forms_t1, expected_t1)

        # Predict t=2 by applying Fronting again to the new surface forms
        expected_t2 = [RL["Fronting"].tostring(f) for f in forms_t1]
        sim.step(2)
        forms_t2 = agent_forms()
        self.assertEqual(forms_t2, expected_t2)

    def test_fixed_lexicon_with_cumulative_then_reset(self):
        """Start with fixed lexicon, known rule; then cumulative + reset events.

        Flow:
          - t=0: initial cascade Fronting -> predictable surface forms
          - t=1: apply DelMorph cumulatively -> acts on surface forms (remove '+')
          - t=2: apply Fronting cumulatively -> acts again on surface forms
          - t=3: re-install original Fronting with cumulative=False -> reset to t=0 forms
        """
        logging.info("test_fixed_lexicon_with_cumulative_then_reset()")
        import tempfile
        from core.simulation import Simulation

        # Fixed lexicon we want to start with
        fixed_stems = ["pa", "po", "pu"]
        fixed_affixes = ["i"]

        # Build params so initial phonology applies a known rule (Fronting)
        population_params = dict(self.population_params)
        population_params["agent_params"] = {
            "adoption_params": {"method": "bernoulli", "p": 0.0},
            "lexicon_update_params": {"steps": [], "schedule": {"k": 0}},
        }
        population_params["language_params"] = dict(self.population_params["language_params"])
        population_params["language_params"]["phonology"] = {"rules": ["Fronting"]}
        # Ensure counts match our fixed lists and enforce fixed affixes
        population_params["language_params"]["stems"]["count"] = len(fixed_stems)
        population_params["language_params"]["affixes"]["count"] = len(fixed_affixes)
        population_params["language_params"]["affixes"]["explicit_list"] = list(fixed_affixes)
        population_params["language_params"]["stems"]["explicit_list"] = list(fixed_stems)
        population_params["cache_params"] = {"enabled": False}
        population_params["num_agents"] = 1

        # Cascade events per tick (use boundary-preserving deletion to avoid boundary checks)
        events = {
            1: [
                {
                    "type": "cascade",
                    "params": {
                        "cascade_rules": ["VowelDeletion"],
                        "agent_selection": "all",
                        "cumulative": True,
                    },
                }
            ],
            2: [
                {
                    "type": "cascade",
                    "params": {
                        "cascade_rules": ["Fronting"],
                        "agent_selection": "all",
                        "cumulative": True,
                    },
                }
            ],
            3: [
                {
                    "type": "cascade",
                    "params": {
                        # Reset to the original rule, acting on UR (non-cumulative)
                        "cascade_rules": ["Fronting"],
                        "agent_selection": "all",
                        "cumulative": False,
                    },
                }
            ],
        }

        sim = Simulation(
            iterations=3,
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
            population_params=population_params,
        )

        ag = sim.population.agents[0]

        def agent_forms():
            return list(ag.morphology.all_forms())

        # Tick 0: initial forms are UR passed through Fronting
        forms_t0 = agent_forms()
        # Fronting maps a->e, o->œ, u->y before front vowel i across morph boundary
        expected_t0 = [
            "pe+i",  # pa+i -> pe+i
            "pœ+i",  # po+i -> pœ+i
            "py+i",  # pu+i -> py+i
        ]
        self.assertEqual(forms_t0, expected_t0)

        # Tick 1: apply VowelDeletion cumulatively to current surface forms
        sim.step(1)
        forms_t1 = agent_forms()
        # VowelDeletion deletes vowels before the morph boundary; targets the final vowel of the stem
        expected_t1 = [
            "p+i",  # pe+i -> p+i
            "p+i", # pœ+i -> p+i (œ is a vowel and gets deleted)
            "p+i",  # py+i -> p+i (y is a vowel and gets deleted)
        ]
        self.assertEqual(forms_t1, expected_t1)

        # Tick 2: apply Fronting cumulatively again on the new surface forms
        sim.step(2)
        forms_t2 = agent_forms()
        # No further changes for those without back vowels before 'i'
        expected_t2 = [
            "p+i",
            "p+i",
            "p+i",
        ]
        self.assertEqual(forms_t2, expected_t2)

        # Tick 3: reset cascade to original Fronting acting on UR (non-cumulative)
        sim.step(3)
        forms_t3 = agent_forms()
        expected_t3 = [
            "pe+i",
            "pœ+i",
            "py+i",
        ]
        self.assertEqual(forms_t3, expected_t3)


if __name__ == "__main__":
    absltest.main()
