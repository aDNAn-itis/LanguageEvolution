"""Tests for targeting compression policy changes to subsets of agents."""

from absl.testing import absltest

from core.population import Population


class TestCompressionPolicyTargeting(absltest.TestCase):
    def setUp(self):
        super().setUp()
        self.population_params = {
            "num_agents": 6,
            "utterance_length": 1,
            "agent_params": {
                "adoption_params": {"method": "bernoulli", "p": 0.0},
                "compression_params": {"method": "drastic", "thresh": 0.9},
                "compression_interval": 1,
                "compression_start": 0,
                "contact_policy_params": {"method": "broadcast"},
            },
            "network_params": {"kind": "scale_free", "seed": 1, "num_components": 1},
            "language_params": {
                "stems": {"template": "CVC", "count": 10},
                "affixes": {"template": "VC", "count": 3},
                "phonology": {"rules": []},
                "dialects": 1,
                "dialect_different_stems": 0,
                "dialect_different_affixes": 0,
            },
            "seed": 42,
            "cache_params": {"enabled": False},
        }

    def test_set_compression_policy_component_only(self):
        pop = Population(**self.population_params)

        # Force a split so there are multiple component IDs to target.
        pop.split(num_components=2, seed=123, within_kind="keep")
        comp_map = pop._component_map()
        self.assertGreaterEqual(len(comp_map.keys()), 2)

        # Target component 0 only.
        pop.set_compression_policy(
            policy={"method": "snap_to_shape", "r": 0.2, "thresh": 0.7},
            agent_selection="component",
            selection_params={"component_id": 0},
        )

        for idx, ag in enumerate(pop.agents):
            if idx in comp_map[0]:
                self.assertEqual(ag.compression_policy.__class__.__name__, "SnapToShapeSimplify")
            else:
                self.assertEqual(ag.compression_policy.__class__.__name__, "DrasticSimplify")

    def test_set_compression_policy_explicit_agent_ids(self):
        pop = Population(**self.population_params)

        pop.set_compression_policy(
            policy={"method": "snap_to_shape", "r": 0.2, "thresh": 0.7},
            agent_selection="agents",
            selection_params={"agent_ids": [1, 4]},
        )

        for idx, ag in enumerate(pop.agents):
            if idx in {1, 4}:
                self.assertEqual(ag.compression_policy.__class__.__name__, "SnapToShapeSimplify")
            else:
                self.assertEqual(ag.compression_policy.__class__.__name__, "DrasticSimplify")


if __name__ == "__main__":
    absltest.main()

