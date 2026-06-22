"""Tests for targeting adoption policy changes to subsets of agents."""

from absl.testing import absltest

from core.population import Population


class TestAdoptionPolicyTargeting(absltest.TestCase):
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

    def test_set_adoption_policy_explicit_agent_ids(self):
        pop = Population(**self.population_params)

        pop.set_adoption_policy(
            policy={"method": "bernoulli", "p": 0.25, "novelty": 0.5},
            agent_selection="agents",
            selection_params={"agent_ids": [1, 4]},
            seed=123,
        )

        for idx, ag in enumerate(pop.agents):
            if idx in {1, 4}:
                self.assertEqual(
                    ag.adoption_policy.__class__.__name__, "BernoulliAdoption"
                )
                self.assertEqual(ag.adoption_policy.p, 0.25)
                self.assertEqual(ag.adoption_policy.novelty, 0.5)
            else:
                self.assertEqual(ag.adoption_policy.p, 0.0)
                self.assertEqual(ag.adoption_policy.novelty, 0.0)


if __name__ == "__main__":
    absltest.main()
