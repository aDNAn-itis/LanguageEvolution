"""Tests for learner factory and LearnerFunction (build from mentor list)."""

from absl import logging
from absl.testing import absltest

import core.forms.morphology as morph
from core.forms.utils import stem_and_affix, make_form
from core.phonology.phonrules import Cascade
from core.agent import Agent
from core.ilm import LearnerFunction, make_learner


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


def make_small_morph_with_stems(stems) -> morph.Morphology:
    """3 lexemes × 3 slots morphology with custom stem keys."""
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
        """Factory returns LearnerFunction with defaults or explicit mix."""
        logging.info("test_make_learner_defaults_and_named()")
        l_default = make_learner({})
        l_named = make_learner({"mix": "per_form"})
        self.assertIsInstance(l_default, LearnerFunction)
        self.assertIsInstance(l_named, LearnerFunction)

    def test_base_learner_deepcopies_mentor_morphology(self) -> None:
        """Learner gets a deep-copied morphology: equal values, distinct objects."""
        logging.info("test_base_learner_deepcopies_mentor_morphology()")
        base = make_small_morph()
        mentor = make_agent(1, base)
        learner_ag = make_agent(2, base)

        # Ensure learner is initially different from mentor by mutating learner
        si, ai = 0, 0
        learner_ag.morphology.set_form(si, ai, alt_form(learner_ag.morphology.get_form(si, ai)))
        self.assertNotEqual(
            mentor.morphology.get_form(si, ai),
            learner_ag.morphology.get_form(si, ai),
        )

        learner_fn = make_learner({})
        learner_fn(mentor, learner_ag)

        # Values match after learning
        self.assertEqual(
            mentor.morphology.get_form(si, ai),
            learner_ag.morphology.get_form(si, ai),
        )

        # Distinct objects (deep copy), not the same reference
        self.assertIsNot(mentor.morphology, learner_ag.morphology)

        # Mutating the learner's morphology now must NOT affect the mentor
        si2, ai2 = 1, 1
        before_mentor = mentor.morphology.get_form(si2, ai2)
        learner_ag.morphology.set_form(si2, ai2, alt_form(before_mentor))
        self.assertNotEqual(learner_ag.morphology.get_form(si2, ai2), before_mentor)
        self.assertEqual(mentor.morphology.get_form(si2, ai2), before_mentor)

    def test_copy_preserves_derived_properties_but_detaches_state(self) -> None:
        """
        Signatures/paradigms recompute correctly in the copy, and further changes
        in the learner do not leak back into the mentor's distributions.
        """
        logging.info("test_copy_preserves_derived_properties_but_detaches_state()")
        base = make_small_morph()
        parent = make_agent(10, base)
        child = make_agent(11, base)

        # Make parent carry a visible alternation so derived stats are nontrivial
        si, ai = 2, 1
        parent_initial = parent.morphology.get_form(si, ai)
        parent.morphology.set_form(si, ai, alt_form(parent_initial))

        learner = LearnerFunction(mix="per_form")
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

    def test_learner_overwrite_entire_morphology(self) -> None:
        """Learner overwrites the learner agent's existing morphology wholesale."""
        logging.info("test_learner_overwrite_entire_morphology()")
        m1 = make_small_morph()
        m2 = make_small_morph()

        # Diverge m2 (future learner) visibly
        si, ai = 0, 2
        m2.set_form(si, ai, alt_form(m2.get_form(si, ai)))

        mentor = make_agent(21, m1)
        learner_ag = make_agent(22, m2)

        # Precondition: learner differs from mentor
        self.assertNotEqual(
            mentor.morphology.get_form(si, ai),
            learner_ag.morphology.get_form(si, ai),
        )

        LearnerFunction(mix="per_form")(mentor, learner_ag)

        # Post: learner exactly equals mentor's entry for that cell
        self.assertEqual(
            mentor.morphology.get_form(si, ai),
            learner_ag.morphology.get_form(si, ai),
        )

        # And future mutations of mentor do not touch learner (detached)
        mentor.morphology.set_form(si, ai, alt_form(mentor.morphology.get_form(si, ai)))
        self.assertNotEqual(
            mentor.morphology.get_form(si, ai),
            learner_ag.morphology.get_form(si, ai),
        )

    def test_random_per_form_mixes_cells(self) -> None:
        """per_form: each (stem, affix) cell comes from one of k mentors at random."""
        logging.info("test_random_per_form_mixes_cells()")
        base = make_small_morph()
        # Create 3 mentors with distinct forms per cell
        m0 = make_agent(0, base)
        m1 = make_agent(1, base)
        m2 = make_agent(2, base)
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                m0.morphology.set_form(si, ai, f"{stem}_P0_{ai}")
                m1.morphology.set_form(si, ai, f"{stem}_P1_{ai}")
                m2.morphology.set_form(si, ai, f"{stem}_P2_{ai}")
        learner_ag = make_agent(99, base)
        learner_fn = make_learner({"seed": 42, "mix": "per_form"})
        learner_fn(m0, learner_ag, mentors=[m0, m1, m2])
        # With fixed seed, learner forms must come from one of the three mentors
        mentor_forms = [{f"{stem}_P{i}_{ai}" for si, stem in enumerate(base.stem_list) for ai in range(len(base.affix_list))} for i in (0, 1, 2)]
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                form = learner_ag.morphology.get_form(si, ai)
                self.assertIn(form, mentor_forms[0] | mentor_forms[1] | mentor_forms[2])
        # Learner should not be identical to any single mentor (extremely unlikely with 9 cells)
        for ment in (m0, m1, m2):
            diff = sum(
                1 for si in range(len(base.stem_list)) for ai in range(len(base.affix_list))
                if learner_ag.morphology.get_form(si, ai) != ment.morphology.get_form(si, ai)
            )
            self.assertGreater(diff, 0, f"Learner should differ from mentor {ment.idx}")

    def test_weighted_per_form_uses_mentor_weights(self) -> None:
        """mentor_weights bias donor choice during per_form mixing."""
        logging.info("test_weighted_per_form_uses_mentor_weights()")
        base = make_small_morph()
        m0 = make_agent(0, base)
        m1 = make_agent(1, base)
        m2 = make_agent(2, base)
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                m0.morphology.set_form(si, ai, f"{stem}_W0_{ai}")
                m1.morphology.set_form(si, ai, f"{stem}_W1_{ai}")
                m2.morphology.set_form(si, ai, f"{stem}_W2_{ai}")
        learner_ag = make_agent(99, base)
        learner_fn = make_learner({"seed": 123, "mix": "per_form"})
        learner_fn(
            m0,
            learner_ag,
            mentors=[m0, m1, m2],
            mentor_weights=[1.0, 0.0, 0.0],
        )
        for si in range(len(base.stem_list)):
            for ai in range(len(base.affix_list)):
                self.assertEqual(
                    learner_ag.morphology.get_form(si, ai),
                    m0.morphology.get_form(si, ai),
                )

    def test_random_per_paradigm_inherits_whole_paradigm(self) -> None:
        """per_paradigm: each stem's full paradigm comes from one mentor."""
        logging.info("test_random_per_paradigm_inherits_whole_paradigm()")
        base = make_small_morph()
        m0 = make_agent(0, base)
        m1 = make_agent(1, base)
        m2 = make_agent(2, base)
        for si, stem in enumerate(base.stem_list):
            for ai in range(len(base.affix_list)):
                m0.morphology.set_form(si, ai, f"{stem}_P0_{ai}")
                m1.morphology.set_form(si, ai, f"{stem}_P1_{ai}")
                m2.morphology.set_form(si, ai, f"{stem}_P2_{ai}")
        learner_ag = make_agent(99, base)
        learner_fn = make_learner({"seed": 7, "mix": "per_paradigm"})
        learner_fn(m0, learner_ag, mentors=[m0, m1, m2])
        # Each stem's paradigm must match one mentor's paradigm for that stem
        for si, stem in enumerate(base.stem_list):
            learner_paradigm = tuple(learner_ag.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            m0_paradigm = tuple(m0.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            m1_paradigm = tuple(m1.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            m2_paradigm = tuple(m2.morphology.get_form(si, ai) for ai in range(len(base.affix_list)))
            self.assertIn(learner_paradigm, (m0_paradigm, m1_paradigm, m2_paradigm))

    def test_mixing_uses_lexeme_slot_indices_not_stem_keys(self) -> None:
        """Mixing should work when mentors have different stem keys."""
        logging.info("test_mixing_uses_lexeme_slot_indices_not_stem_keys()")
        base = make_small_morph_with_stems(["a0", "a1", "a2"])
        m0 = make_agent(0, make_small_morph_with_stems(["a0", "a1", "a2"]))
        m1 = make_agent(1, make_small_morph_with_stems(["b0", "b1", "b2"]))
        m2 = make_agent(2, make_small_morph_with_stems(["c0", "c1", "c2"]))

        for si in range(3):
            for ai in range(3):
                m0.morphology.set_form(si, ai, f"IDX{si}_{ai}_M0")
                m1.morphology.set_form(si, ai, f"IDX{si}_{ai}_M1")
                m2.morphology.set_form(si, ai, f"IDX{si}_{ai}_M2")

        learner_ag = make_agent(99, base)
        learner_fn = make_learner({"seed": 11, "mix": "per_form"})
        learner_fn(m0, learner_ag, mentors=[m0, m1, m2])

        for si in range(3):
            for ai in range(3):
                self.assertIn(
                    learner_ag.morphology.get_form(si, ai),
                    {
                        f"IDX{si}_{ai}_M0",
                        f"IDX{si}_{ai}_M1",
                        f"IDX{si}_{ai}_M2",
                    },
                )


if __name__ == "__main__":
    absltest.main()
