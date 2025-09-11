"""Tests for adoption policies."""

from collections import Counter
from typing import Tuple

from absl import logging
from absl.testing import absltest

from core.adoption import (
    BernoulliAdoption,
    DegreeAdoption,
    CumulativeAdoption,
    SemanticRouter,
    ObjectiveAdoption,
)
from core.forms.morphology import Morphology
from core.phonology.phonrules import Cascade
from core.forms.utils import stem_and_suffix, make_form


# ----------------- minimal helpers/fixtures -----------------


class DummyAgent:
    """Minimal agent compatible with the adoption policies."""

    def __init__(self, idx, morphology, degree=0):
        self.idx = idx
        self.morphology = morphology
        self.other_agents = [object()] * int(degree)  # len() = degree
        self.inbox = Counter()


def small_morph() -> Morphology:
    """Tiny 3-slot × 3-lexeme morphology with an empty cascade."""
    stems = ["ab'a", "aba", "ab'a"]
    affixes = ["ka", "t'i", "no"]
    slot_freqs = [0.5, 0.3, 0.2]
    cascade = Cascade(*[])  # no rules
    return Morphology(
        stem_list=stems,
        affix_list=affixes,
        slot_frequencies=slot_freqs,
        cascade=cascade,
    )


def alt_form(form: str) -> str:
    """Change the stem but keep the suffix."""
    base, suf = stem_and_suffix(form)
    return make_form(base + "_alt", suf)


def row_signature_after(
    morph: Morphology, stem_id: int, slot_id: int, new_form: str
) -> Tuple[int, ...]:
    """Compute σ' by overriding one slot (no mutation)."""
    stem = morph.stem_list[int(stem_id)]
    forms = list(morph.word_forms[stem].forms)
    forms[int(slot_id)] = str(new_form)
    return morph.signature_from_slots(forms)


class DummySemanticsSpace:
    """Toy semantic space for SemanticRouter routing."""

    def __init__(self, L: int, S: int):
        self.L = int(L)
        self.S = int(S)
        # For temperature > 0, SemanticRouter expects matrices; we use temp=0 in tests.

    def meaning(self, *, lexeme_index: int, slot_index: int):
        # Vector content irrelevant when route_temperature==0.0
        return [lexeme_index, slot_index, 1.0]

    def nearest_slot(self, vec) -> int:
        # deterministically route to the next slot
        s = int(vec[1])
        return (s + 1) % self.S

    def nearest_lexeme(self, vec) -> int:
        # deterministically route to the next lexeme
        l = int(vec[0])
        return (l + 1) % self.L


class AdoptionPolicyTester(absltest.TestCase):

    # ---------- BernoulliAdoption ----------

    def test_bernoulli_adopts_with_p1(self) -> None:
        logging.info("test_bernoulli_adopts_with_p1()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        speaker = DummyAgent(idx=1, morphology=small_morph(), degree=3)
        listener.other_agents = [speaker]

        stem_id, slot_id = 0, 0
        current = morph.get_form(stem_id, slot_id)
        candidate = alt_form(current)

        # Inbox has 3 tokens of candidate form
        listener.inbox = Counter({(speaker.idx, stem_id, slot_id, candidate): 3})

        pol = BernoulliAdoption(p=1.0)  # always adopt when different
        changed = pol(listener=listener)

        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), candidate)
        self.assertEqual(listener.inbox, Counter())  # cleared
        self.assertEqual(morph.transfers[stem_id], 1)

    def test_bernoulli_stem_form_is_target_updates_row(self) -> None:
        logging.info("test_bernoulli_stem_form_is_target_updates_row()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        speaker = DummyAgent(idx=1, morphology=small_morph(), degree=2)
        listener.other_agents = [speaker]

        # Target lexeme row 1, change slot 2 but propagate stem to all slots
        stem_id, slot_id = 1, 2
        current = morph.get_form(stem_id, slot_id)
        candidate = alt_form(current)

        listener.inbox = Counter({(speaker.idx, stem_id, slot_id, candidate): 1})

        pol = BernoulliAdoption(p=1.0, stem_form_is_target=True)
        changed = pol(listener=listener)
        self.assertTrue(changed)

        # All slots for this lexeme should share the new stem
        base_new, _ = stem_and_suffix(candidate)
        stem = morph.stem_list[stem_id]
        row_forms = morph.word_forms[stem].forms
        for f in row_forms:
            b, _ = stem_and_suffix(f)
            self.assertEqual(b, base_new)

    # ---------- DegreeAdoption ----------

    def test_degree_adoption_requires_positive_degree(self) -> None:
        logging.info("test_degree_adoption_requires_positive_degree()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        # speaker_zero has degree 0 -> p_eff = 0; speaker_hi has degree > 0
        speaker_zero = DummyAgent(idx=1, morphology=small_morph(), degree=0)
        speaker_hi = DummyAgent(idx=2, morphology=small_morph(), degree=10)
        listener.other_agents = [speaker_zero, speaker_hi]

        stem_id, slot_id = 2, 1
        current = morph.get_form(stem_id, slot_id)
        cand0 = alt_form(current)
        cand1 = alt_form(current) + "_hi"

        listener.inbox = Counter(
            {
                (
                    speaker_zero.idx,
                    stem_id,
                    slot_id,
                    cand0,
                ): 5,  # cannot adopt (p_eff=0)
                (speaker_hi.idx, stem_id, slot_id, cand1): 1,  # can adopt (p_eff=1)
            }
        )

        pol = DegreeAdoption(p=1.0)  # p_eff = p * degree
        changed = pol(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), cand1)

    # ---------- CumulativeAdoption ----------

    def test_cumulative_argmax_uniform(self) -> None:
        logging.info("test_cumulative_argmax_uniform()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        s1 = DummyAgent(idx=1, morphology=small_morph(), degree=1)
        s2 = DummyAgent(idx=2, morphology=small_morph(), degree=5)
        listener.other_agents = [s1, s2]

        stem_id, slot_id = 0, 2
        current = morph.get_form(stem_id, slot_id)
        c1 = alt_form(current)
        c2 = alt_form(current) + "_x"

        # Uniform weights -> pure counts decide (c2 wins 4 vs 3)
        listener.inbox = Counter(
            {
                (s1.idx, stem_id, slot_id, c1): 3,
                (s2.idx, stem_id, slot_id, c2): 4,
            }
        )

        pol = CumulativeAdoption(combine="argmax", weight="uniform")
        changed = pol(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), c2)

    def test_cumulative_argmax_degree_weighting(self) -> None:
        logging.info("test_cumulative_argmax_degree_weighting()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        # Same counts, but degree-weighted mass makes c_hi win
        s_hi = DummyAgent(idx=1, morphology=small_morph(), degree=12)
        s_lo = DummyAgent(idx=2, morphology=small_morph(), degree=0)
        listener.other_agents = [s_hi, s_lo]

        stem_id, slot_id = 1, 1
        current = morph.get_form(stem_id, slot_id)
        c_hi = alt_form(current)
        c_lo = alt_form(current) + "_lo"

        listener.inbox = Counter(
            {
                (s_hi.idx, stem_id, slot_id, c_hi): 2,
                (s_lo.idx, stem_id, slot_id, c_lo): 2,
            }
        )

        pol = CumulativeAdoption(combine="argmax", weight="degree", degree_exponent=1.0)
        changed = pol(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), c_hi)

    def test_cumulative_sample_path(self) -> None:
        logging.info("test_cumulative_sample_path()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        s1 = DummyAgent(idx=1, morphology=small_morph(), degree=1)
        listener.other_agents = [s1]

        stem_id, slot_id = 2, 0
        current = morph.get_form(stem_id, slot_id)
        only = alt_form(current)

        # Single positive-mass candidate ensures the sampling branch is exercised
        listener.inbox = Counter({(s1.idx, stem_id, slot_id, only): 1})
        pol = CumulativeAdoption(combine="sample", weight="uniform", seed=123)
        changed = pol(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), only)

    # ---------- SemanticRouter ----------

    def test_semantic_router_routes_slot_then_adopts(self) -> None:
        logging.info("test_semantic_router_routes_slot_then_adopts()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        speaker = DummyAgent(idx=1, morphology=small_morph(), degree=3)
        listener.other_agents = [speaker]
        # attach semantic space
        listener.semantics_space = DummySemanticsSpace(
            L=len(morph.stem_list), S=len(morph.affix_list)
        )

        stem_id, slot_id = 0, 0
        current_target = morph.get_form(
            stem_id, (slot_id + 1)
        )  # route moves us to slot 1
        candidate = alt_form(current_target)

        # Token "aimed" at slot 0 will be routed to slot 1
        listener.inbox = Counter({(speaker.idx, stem_id, slot_id, candidate): 2})

        router = SemanticRouter(
            base={"method": "bernoulli", "p": 1.0},
            route_slots=True,
            route_lexemes=False,
            route_temperature=0.0,  # use nearest_* methods
            route_probability=1.0,
        )
        changed = router(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, (slot_id + 1)), candidate)
        # Original (unrouted) slot remains unchanged
        self.assertNotEqual(morph.get_form(stem_id, slot_id), candidate)

    def test_semantic_router_routes_lexeme(self) -> None:
        logging.info("test_semantic_router_routes_lexeme()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        speaker = DummyAgent(idx=1, morphology=small_morph(), degree=3)
        listener.other_agents = [speaker]
        listener.semantics_space = DummySemanticsSpace(
            L=len(morph.stem_list), S=len(morph.affix_list)
        )

        stem_id, slot_id = 1, 2
        target_lexeme = stem_id + 1
        current = morph.get_form(target_lexeme, slot_id)
        candidate = alt_form(current)

        # Routed lexeme should change, not the original stem_id
        listener.inbox = Counter({(speaker.idx, stem_id, slot_id, candidate): 1})

        router = SemanticRouter(
            base={"method": "bernoulli", "p": 1.0},
            route_slots=False,
            route_lexemes=True,
            route_temperature=0.0,
            route_probability=1.0,
        )
        changed = router(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(target_lexeme, slot_id), candidate)
        self.assertNotEqual(morph.get_form(stem_id, slot_id), candidate)

    # ---------- ObjectiveAdoption ----------

    def test_objective_fit_only_accepts(self) -> None:
        logging.info("test_objective_fit_only_accepts()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        s = DummyAgent(idx=1, morphology=small_morph(), degree=1)
        listener.other_agents = [s]

        stem_id, slot_id = 0, 1
        current = morph.get_form(stem_id, slot_id)
        candidate = alt_form(current)

        listener.inbox = Counter({(s.idx, stem_id, slot_id, candidate): 5})

        pol = ObjectiveAdoption(
            weight="uniform",
            combine="argmax",
            accept="greedy",
            lambda_fit=1.0,
            lambda_H=0.0,
            lambda_k=0.0,
            lambda_sig=0.0,
        )
        changed = pol(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), candidate)

    def test_objective_k_penalty_rejects(self) -> None:
        logging.info("test_objective_k_penalty_rejects()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        s = DummyAgent(idx=1, morphology=small_morph(), degree=1)
        listener.other_agents = [s]

        # Ensure current row has k=1 (all slots same stem)
        f0 = morph.get_form(2, 0)
        morph.set_form(2, 1, f0)
        morph.set_form(2, 2, f0)

        stem_id, slot_id = 2, 2
        candidate = alt_form(f0)  # would create a new allomorph -> k increases

        listener.inbox = Counter({(s.idx, stem_id, slot_id, candidate): 2})

        pol = ObjectiveAdoption(
            weight="uniform",
            combine="argmax",
            accept="greedy",
            lambda_fit=0.0,
            lambda_H=0.0,
            lambda_k=100.0,
            lambda_sig=0.0,
        )
        changed = pol(listener=listener)
        self.assertFalse(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), f0)

    def test_objective_signature_prediction_matches_after_commit(self) -> None:
        logging.info("test_objective_signature_prediction_matches_after_commit()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        s = DummyAgent(idx=1, morphology=small_morph(), degree=1)
        listener.other_agents = [s]

        stem_id, slot_id = 1, 0
        current = morph.get_form(stem_id, slot_id)
        candidate = alt_form(current)
        predicted = row_signature_after(morph, stem_id, slot_id, candidate)

        listener.inbox = Counter({(s.idx, stem_id, slot_id, candidate): 1})

        pol = ObjectiveAdoption(
            weight="uniform",
            combine="argmax",
            accept="greedy",
            lambda_fit=1.0,
            lambda_H=0.0,
            lambda_k=0.0,
            lambda_sig=0.0,
        )
        self.assertTrue(pol(listener=listener))
        self.assertEqual(tuple(morph.signatures[stem_id]), tuple(predicted))

    def test_objective_metropolis_can_accept_against_penalty(self) -> None:
        logging.info("test_objective_metropolis_can_accept_against_penalty()")
        morph = small_morph()
        listener = DummyAgent(idx=0, morphology=morph, degree=0)
        s = DummyAgent(idx=1, morphology=small_morph(), degree=1)
        listener.other_agents = [s]

        stem_id, slot_id = 0, 2
        current = morph.get_form(stem_id, slot_id)
        candidate = alt_form(current)

        listener.inbox = Counter({(s.idx, stem_id, slot_id, candidate): 1})

        pol = ObjectiveAdoption(
            weight="uniform",
            combine="argmax",
            accept="metropolis",
            temperature=1.0,
            lambda_fit=0.0,
            lambda_H=0.0,
            lambda_k=0.0,
            lambda_sig=0.0,
            seed=0,
        )
        # probability of accepting is 1.0
        changed = pol(listener=listener)
        self.assertTrue(changed)
        self.assertEqual(morph.get_form(stem_id, slot_id), candidate)

    # ---------- Cross-policy: stem_change flag ----------

    def test_stem_change_flag_records_when_speaker_stem_differs(self) -> None:
        logging.info("test_stem_change_flag_records_when_speaker_stem_differs()")
        # Listener and speaker have different stem string at index 0
        morph_listener = small_morph()
        morph_speaker = small_morph()
        morph_speaker.stem_list[0] = "wugX"  # differ from listener

        listener = DummyAgent(idx=0, morphology=morph_listener, degree=0)
        speaker = DummyAgent(idx=1, morphology=morph_speaker, degree=3)
        listener.other_agents = [speaker]

        stem_id, slot_id = 0, 1
        current = morph_listener.get_form(stem_id, slot_id)
        candidate = alt_form(current)

        # Use cumulative adoption so we exercise the top_speaker + stem_change path
        listener.inbox = Counter({(speaker.idx, stem_id, slot_id, candidate): 4})
        pol = CumulativeAdoption(combine="argmax", weight="uniform")
        changed = pol(listener=listener)

        self.assertTrue(changed)
        self.assertTrue(morph_listener.stem_changes[stem_id])  # stem_change recorded


if __name__ == "__main__":
    absltest.main()
