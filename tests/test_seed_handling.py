"""Regression tests for top-level seed propagation."""

from absl.testing import absltest

from core.forms.morphology import Morphology
from core.phonology.phonrules import Cascade
from core.population_utils import make_blank_morphology_like
from core.utils import normalise_yaml


def _base_cfg(seed: int) -> dict:
    return {
        "seed": int(seed),
        "language": {
            "stems": {"template": "S_CVC", "count": 4},
            "affixes": {"template": "S_V", "count": 3},
            "phonology": {"rules": []},
            "dialects": 1,
        },
        "agent": {
            "adoption_policy": {"method": "bernoulli", "p": 0.0},
            "compression_policy": {"method": "drastic", "thresh": 1.0},
            "contact_policy": {"method": "broadcast"},
        },
        "population": {
            "num_agents": 4,
            "utterance_length": 2,
            "network": {"kind": "complete"},
        },
        "simulation": {
            "iterations": 1,
            "scheduler": {"kind": "sync"},
            "events": [],
        },
        "output": {
            "log_frequency": 1,
            "data_dir": "",
            "overwrite_output_dir": False,
            "agent_stats": {},
            "pop_stats": {},
            "summary_stats": {},
        },
        "ilm": {
            "ticks_per_generation": 1,
            "mentorship": {"mode": "one_to_one"},
            "network": {"persistence": "nonpersistent", "rebuild_type": "erdos_renyi"},
        },
    }


class SeedHandlingTests(absltest.TestCase):
    def test_blank_morphology_inherits_source_seed(self) -> None:
        src = Morphology(
            stem_list=["wug", "blick", "narp"],
            affix_list=["-a", "-b", "-c"],
            slot_frequencies=[1.0, 1.0, 1.0],
            cascade=Cascade(*[]),
            seed=777,
        )
        blank = make_blank_morphology_like(src)
        self.assertEqual(blank.seed, 777)

    def test_normalise_yaml_derives_ilm_network_seed(self) -> None:
        cfg1 = normalise_yaml(_base_cfg(seed=123))
        cfg2 = normalise_yaml(_base_cfg(seed=123))
        cfg3 = normalise_yaml(_base_cfg(seed=124))

        s1 = cfg1["ilm_params"]["network"]["seed"]
        s2 = cfg2["ilm_params"]["network"]["seed"]
        s3 = cfg3["ilm_params"]["network"]["seed"]

        self.assertIsInstance(s1, int)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)


if __name__ == "__main__":
    absltest.main()

