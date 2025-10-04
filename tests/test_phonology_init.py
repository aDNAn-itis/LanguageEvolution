from absl.testing import absltest

import random

import core.phonology.phonrules as phonrules
from core.population_utils import build_morphologies_with_cache


def _base_language_params():
    # Minimal valid language params; templates must exist in core.lexicon.templates
    return {
        "stems": {"template": "S_CVC", "count": 4},
        "affixes": {"template": "S_V", "count": 3},
        # dialect values will be filled per test
        "dialects": 1,
        "agent_is_dialect": False,
        "phonology": {},
    }


class PhonologyInitTests(absltest.TestCase):
    def test_empty_rules_yields_empty_cascade_single_dialect(self):
        lp = _base_language_params()
        lp["dialects"] = 1
        lp["phonology"]["rules"] = []  # explicit empty list

        rng = random.Random(0)
        morphs = build_morphologies_with_cache(
            num_agents=3,
            language_params=lp,
            rng=rng,
            cache_params={"enabled": False},
            seed=123,
        )

        for m in morphs:
            self.assertIsInstance(m.cascade, phonrules.Cascade)
            self.assertEqual(getattr(m.cascade, "num_rules", None), 0)
            self.assertEqual(getattr(m.cascade, "rule_names", None), [])

    def test_empty_rules_with_multiple_dialects_all_empty(self):
        lp = _base_language_params()
        lp["dialects"] = 2
        lp["agent_is_dialect"] = True  # agent idx -> dialect idx
        lp["phonology"]["rules"] = []  # explicit empty list

        rng = random.Random(1)
        morphs = build_morphologies_with_cache(
            num_agents=2,
            language_params=lp,
            rng=rng,
            cache_params={"enabled": False},
            seed=456,
        )

        self.assertEqual(len(morphs), 2)
        for m in morphs:
            self.assertIsInstance(m.cascade, phonrules.Cascade)
            self.assertEqual(m.cascade.num_rules, 0)
            self.assertEqual(m.cascade.rule_names, [])

    def test_missing_rules_falls_back_to_presets(self):
        lp = _base_language_params()
        lp["dialects"] = 1
        # Do not set lp["phonology"]["rules"] at all → fallback to presets

        rng = random.Random(2)
        morphs = build_morphologies_with_cache(
            num_agents=1,
            language_params=lp,
            rng=rng,
            cache_params={"enabled": False},
            seed=789,
        )

        self.assertEqual(len(morphs), 1)
        m = morphs[0]
        self.assertIsInstance(m.cascade, phonrules.Cascade)
        # Should have at least one rule from a preset bundle
        self.assertGreater(m.cascade.num_rules, 0)
        self.assertTrue(len(m.cascade.rule_names) > 0)


if __name__ == "__main__":
    absltest.main()


