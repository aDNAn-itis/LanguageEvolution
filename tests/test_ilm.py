"""Tests for learner factory and LearnerFunction (deep-copy behavior)."""

from absl import logging
from absl.testing import absltest

import core.forms.morphology as morph
from core.forms.utils import stem_and_affix, make_form
from core.phonology.phonrules import Cascade
from core.agent import Agent
from core.ilm import LearnerFunction, RandomFromKLearner, make_learner


# ----------------- helpers -----------------


def make_small_morph() -> morph.Morphology:
    """3 lexemes × 3 slots morphology with empty cascade."""
    stems = ["wug", "blick", "narp"]
    affixes = ["-a", "-b", "-c"]
    slot_freqs = [1.0, 1.0, 1.0]
    return morph.Morphology(
        stem_list=stems,
        affix_list=affixes,
        slot_frequencies=slot_freqs,
        cascade=Cascade(*[]),
    )


def alt_form(form: str) -> str:
    base, suf = stem_and_affix(form)
    return make_form(base + "_alt", suf)


def make_agent(idx: int, base_morph: morph.Morphology) -> Agent:
    """Minimal agent with no-op-ish policies for these tests."""
    return Agent(
        idx=idx,
        morphology=base_morph,
        utterance_length=1,
        adoption_params={"method": "bernoulli", "p": 0.0},
        compression_params={"method": "drastic", "thresh": 1.0},
        contact_policy_params={"method": "broadcast"},
    )


# ----------------- tests -----------------


class LearnerTester(absltest.TestCase):

    def test_make_learner_defaults_and_named(self) -> None:
        """Factory returns the base learner both by default and when named."""
        logging.info("test_make_learner_defaults_and_named()")
        l_default = make_learner({})
        l_named = make_learner({"method": "base"})
        self.assertIsInstance(l_default, LearnerFunction)
        self.assertIsInstance(l_named, LearnerFunction)

    def test_make_learner_raises_on_unknown(self) -> None:
        """Unknown method should raise KeyError from the registry lookup."""
        logging.info("test_make_learner_raises_on_unknown()")
        with self.assertRaises(KeyError):
            _ = make_learner({"method": "not_a_method"})

    def test_base_learner_deepcopies_parent_morphology(self) -> None:
        """Child gets a deep-copied morphology: equal values, distinct objects."""
        logging.info("test_base_learner_deepcopies_parent_morphology()")
        base = make_small_morph()
        parent = make_agent(1, base)
        child = make_agent(2, base)

        # Ensure child is initially different from parent by mutating child
        si, ai = 0, 0
        child.morphology.set_form(si, ai, alt_form(child.morphology.get_form(si, ai)))
        self.assertNotEqual(
            parent.morphology.get_form(si, ai),
            child.morphology.get_form(si, ai),
        )

        learner = make_learner({"method": "base"})
        learner(parent, child)

        # Values match after learning
        self.assertEqual(
            parent.morphology.get_form(si, ai),
            child.morphology.get_form(si, ai),
        )

        # Distinct objects (deep copy), not the same reference
        self.assertIsNot(parent.morphology, child.morphology)

        # Mutating the child's morphology now must NOT affect the parent
        si2, ai2 = 1, 1
        before_parent = parent.morphology.get_form(si2, ai2)
        child.morphology.set_form(si2, ai2, alt_form(before_parent))
        self.assertNotEqual(child.morphology.get_form(si2, ai2), before_parent)
        self.assertEqual(parent.morphology.get_form(si2, ai2), before_parent)

    def test_copy_preserves_derived_properties_but_detaches_state(self) -> None:
        """
        Signatures/paradigms recompute correctly in the copy, and further changes
        in the child do not leak back into the parent's distributions.
        """
        logging.info("test_copy_preserves_derived_properties_but_detaches_state()")
        base = make_small_morph()
        parent = make_agent(10, base)
        child = make_agent(11, base)

        # Make parent carry a visible alternation so derived stats are nontrivial
        si, ai = 2, 1
        parent_initial = parent.morphology.get_form(si, ai)
        parent.morphology.set_form(si, ai, alt_form(parent_initial))

        learner = LearnerFunction()
        learner(parent, child)

        # After copy: signatures equal row-wise
        for row in range(len(parent.morphology.stem_list)):
            self.assertEqual(
                tuple(parent.morphology.stem_alternation_signature(row)),
                tuple(child.morphology.stem_alternation_signature(row)),
            )

        # Now mutate child's row; parent's derived stats should remain unchanged
        child.morphology.set_form(si, ai, parent_initial)  # revert child’s alternation
        self.assertNotEqual(
            tuple(parent.morphology.stem_alternation_signature(si)),
            tuple(child.morphology.stem_alternation_signature(si)),
        )

    def test_child_overwrite_entire_morphology(self) -> None:
        """Learner overwrites the child's existing morphology wholesale."""
        logging.info("test_child_overwrite_entire_morphology()")
        m1 = make_small_morph()
        m2 = make_small_morph()

        # Diverge m2 (future child) visibly
        si, ai = 0, 2
        m2.set_form(si, ai, alt_form(m2.get_form(si, ai)))

        parent = make_agent(21, m1)
        child = make_agent(22, m2)

        # Precondition: child differs from parent
        self.assertNotEqual(
            parent.morphology.get_form(si, ai),
            child.morphology.get_form(si, ai),
        )

        LearnerFunction()(parent, child)

        # Post: child exactly equals parent's entry for that cell
        self.assertEqual(
            parent.morphology.get_form(si, ai),
            child.morphology.get_form(si, ai),
        )

        # And future mutations of parent do not touch child (detached)
        parent.morphology.set_form(si, ai, alt_form(parent.morphology.get_form(si, ai)))
        self.assertNotEqual(
            parent.morphology.get_form(si, ai),
            child.morphology.get_form(si, ai),
        )

    def test_random_from_k_per_form_mixes_cells(self) -> None:
        """per_form: each (stem, affix) cell comes from one of k parents at random."""
        logging.info("test_random_from_k_per_form_mixes_cells()")
        base = make_small_morph()
        # Create 3 parents with distinct forms per cell
        p0 = make_agent(0, base)
        p1 = make_agent(1, base)
        p2 = make_agent(2, base)
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                p0.morphology.set_form(si, ai, f"{stem}_P0_{ai}")
                p1.morphology.set_form(si, ai, f"{stem}_P1_{ai}")
                p2.morphology.set_form(si, ai, f"{stem}_P2_{ai}")
        child = make_agent(99, base)
        learner = make_learner({"method": "random_from_k", "seed": 42, "mix": "per_form"})
        learner(p0, child, parents=[p0, p1, p2])
        # With fixed seed, child forms must come from one of the three parents
        parent_forms = [{f"{stem}_P{i}_{ai}" for si, stem in enumerate(base.stem_list) for ai in range(len(base.affix_list))} for i in (0, 1, 2)]
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                form = child.morphology.get_form(si, ai)
                self.assertIn(form, parent_forms[0] | parent_forms[1] | parent_forms[2])
        # Child should not be identical to any single parent (extremely unlikely with 9 cells)
        for p in (p0, p1, p2):
            diff = sum(
                1 for si in range(len(base.stem_list)) for ai in range(len(base.affix_list))
                if child.morphology.get_form(si, ai) != p.morphology.get_form(si, ai)
            )
            self.assertGreater(diff, 0, f"Child should differ from parent {p.idx}")

    def test_random_from_k_per_paradigm_inherits_whole_paradigm(self) -> None:
        """per_paradigm: each stem's full paradigm comes from one parent."""
        logging.info("test_random_from_k_per_paradigm_inherits_whole_paradigm()")
        base = make_small_morph()
        p0 = make_agent(0, base)
        p1 = make_agent(1, base)
        p2 = make_agent(2, base)
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                p0.morphology.set_form(si, ai, f"{stem}_P0_{ai}")
                p1.morphology.set_form(si, ai, f"{stem}_P1_{ai}")
                p2.morphology.set_form(si, ai, f"{stem}_P2_{ai}")
        child = make_agent(99, base)
        learner = make_learner({"method": "random_from_k", "seed": 7, "mix": "per_paradigm"})
        learner(p0, child, parents=[p0, p1, p2])
        # Each stem's paradigm must match one parent's paradigm for that stem
        for si, stem in enumerate(base.stem_list):
            child_paradigm = tuple(child.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            p0_paradigm = tuple(p0.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            p1_paradigm = tuple(p1.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            p2_paradigm = tuple(p2.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            self.assertIn(child_paradigm, (p0_paradigm, p1_paradigm, p2_paradigm))


if __name__ == "__main__":
    absltest.main()
