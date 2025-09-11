"""Tests for LexiconUpdatePipeline and Agent (no mocks)."""

from collections import Counter
from copy import deepcopy
from typing import Tuple
import numpy as np
from absl import logging
from absl.testing import absltest

import core.forms.morphology as morph
from core.phonology.phonrules import Cascade
from core.agent import LexiconUpdatePipeline, Agent


# ----------------- helpers -----------------


def make_small_morph() -> morph.Morphology:
    """3 lexemes × 3 slots morphology with empty cascade."""
    stems = ["ab'a", "aba", "ab'a"]
    affixes = ["ka", "t'i", "no"]
    slot_freqs = [0.5, 0.3, 0.2]
    return morph.Morphology(
        stem_list=stems,
        affix_list=affixes,
        slot_frequencies=slot_freqs,
        cascade=Cascade(*[]),
    )


def split_form(form: str) -> Tuple[str, str]:
    base, suf = morph.stem_and_suffix(form)
    return base, suf


def alt_form(form: str) -> str:
    base, suf = split_form(form)
    return morph.make_form(base + "_alt", suf)


# ----------------- tests -----------------


class LexiconUpdatePipelineTester(absltest.TestCase):
    def test_pipeline_no_steps_is_noop(self) -> None:
        """Empty pipeline runs and increments counter but makes no changes."""
        logging.info("test_pipeline_no_steps_is_noop()")
        pipe = LexiconUpdatePipeline(
            steps=[],  # no compression/induction steps
            schedule={"k": 0, "repeat": True, "stages": []},
        )
        m = make_small_morph()
        self.assertEqual(pipe.current_operations(), [])  # nothing to run
        changed = pipe(m)
        self.assertFalse(changed)
        self.assertEqual(pipe.counter, 1)

    def test_pipeline_stage_rotation_repeat(self) -> None:
        """Stage index rotates every k calls when repeat=True, even with no steps."""
        logging.info("test_pipeline_stage_rotation_repeat()")
        pipe = LexiconUpdatePipeline(
            steps=[],  # we only test scheduler behavior here
            schedule={
                "k": 2,
                "repeat": True,
                "stages": [
                    {"run": ["compression"]},
                    {"run": ["induction"]},
                ],
            },
        )
        # counter=0..1 -> stage 0
        self.assertEqual(pipe.current_operations(), ["compression"])
        # calling pipe increments the counter
        pipe(make_small_morph())  # counter=1
        self.assertEqual(pipe.current_operations(), ["compression"])
        pipe(make_small_morph())  # counter=2 -> stage 1
        self.assertEqual(pipe.current_operations(), ["induction"])
        pipe(make_small_morph())  # counter=3 -> stage 1
        self.assertEqual(pipe.current_operations(), ["induction"])
        pipe(make_small_morph())  # counter=4 -> wrap to stage 0
        self.assertEqual(pipe.current_operations(), ["compression"])

    def test_pipeline_switch_once(self) -> None:
        """With repeat=False and k=1, schedule switches once and then stays."""
        logging.info("test_pipeline_switch_once()")
        pipe = LexiconUpdatePipeline(
            steps=[],
            schedule={
                "k": 1,
                "repeat": False,
                "stages": [
                    {"run": ["compression"]},  # before k
                    {"run": ["induction"]},  # after k
                ],
            },
        )
        self.assertEqual(pipe.current_operations(), ["compression"])
        pipe(make_small_morph())  # counter=1 -> switch
        self.assertEqual(pipe.current_operations(), ["induction"])
        pipe(make_small_morph())  # stays on stage 1
        self.assertEqual(pipe.current_operations(), ["induction"])

    def test_pipeline_reset(self) -> None:
        """Reset places the counter at a chosen step boundary."""
        logging.info("test_pipeline_reset()")
        pipe = LexiconUpdatePipeline(
            steps=[],
            schedule={
                "k": 2,
                "repeat": True,
                "stages": [{"run": ["compression"]}, {"run": ["induction"]}],
            },
        )
        pipe.reset(step=0)
        self.assertEqual(pipe.current_operations(), ["compression"])
        pipe.reset(step=2)  # jump to start of stage 1 window
        self.assertEqual(pipe.current_operations(), ["induction"])


class AgentTester(absltest.TestCase):
    def test_connect_bidirectional_no_duplicates(self) -> None:
        """Connecting agents is bidirectional and idempotent."""
        logging.info("test_connect_bidirectional_no_duplicates()")
        base = make_small_morph()
        a = Agent(
            idx=1,
            morphology=base,
            utterance_length=1,
            adoption_params={"method": "bernoulli", "p": 0.0},
            lexicon_update_params={
                "steps": [],
                "schedule": {"k": 0, "repeat": True, "stages": []},
            },
            contact_policy_params={"method": "broadcast"},
        )
        b = Agent(
            idx=2,
            morphology=base,
            utterance_length=1,
            adoption_params={"method": "bernoulli", "p": 0.0},
            lexicon_update_params={
                "steps": [],
                "schedule": {"k": 0, "repeat": True, "stages": []},
            },
            contact_policy_params={"method": "broadcast"},
        )
        a.connect(a)  # ignore self
        a.connect(b)
        a.connect(b)  # duplicate ignored
        self.assertIn(b, a.other_agents)
        self.assertIn(a, b.other_agents)
        self.assertEqual(len(a.other_agents), 1)
        self.assertEqual(len(b.other_agents), 1)

    def test_produce_messages_count_and_shape(self) -> None:
        """produce_messages returns len(partners) * utterance_length tuples."""
        logging.info("test_produce_messages_count_and_shape()")
        base = make_small_morph()
        a = Agent(
            idx=1,
            morphology=base,
            utterance_length=7,
            adoption_params={"method": "bernoulli", "p": 0.0},
            lexicon_update_params={"steps": [], "schedule": {"k": 0}},
            contact_policy_params={"method": "broadcast"},
        )
        b = Agent(
            idx=2,
            morphology=base,
            utterance_length=7,
            adoption_params={"method": "bernoulli", "p": 0.0},
            lexicon_update_params={"steps": [], "schedule": {"k": 0}},
            contact_policy_params={"method": "broadcast"},
        )
        a.connect(b)
        msgs = a.produce_messages([b])
        self.assertLen(msgs, 7)
        s_id, r_id, stem_idx, aff_idx, form = msgs[0]
        self.assertEqual(s_id, a.idx)
        self.assertEqual(r_id, b.idx)
        self.assertIsInstance(stem_idx, int)
        self.assertIsInstance(aff_idx, int)
        self.assertIsInstance(form, str)

    def test_communicate_enqueues_and_adopt_clears_when_no_change(self) -> None:
        """Listener queues tokens on communicate; adopt_heard() clears inbox (p=0.0)."""
        logging.info("test_communicate_enqueues_and_adopt_clears_when_no_change()")
        base = make_small_morph()
        a = Agent(
            1,
            base,
            5,
            {"method": "bernoulli", "p": 0.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        b = Agent(
            2,
            base,
            5,
            {"method": "bernoulli", "p": 0.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        a.connect(b)
        a.communicate()
        # b should have exactly utterance_length tokens enqueued
        self.assertEqual(sum(b.inbox.values()), 5)
        changed = b.adopt_heard()
        self.assertFalse(changed)  # forms equal → no adoption
        self.assertEqual(b.inbox, Counter())  # cleared by policy

    def test_adopt_changes_when_hearing_different_form(self) -> None:
        """With p=1.0, hearing a different form updates listener morphology."""
        logging.info("test_adopt_changes_when_hearing_different_form()")
        base = make_small_morph()
        listener = Agent(
            1,
            base,
            1,
            {"method": "bernoulli", "p": 1.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        speaker = Agent(
            2,
            base,
            1,
            {"method": "bernoulli", "p": 1.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        listener.connect(speaker)

        stem_id, slot_id = 0, 0
        # Make speaker emit a *different* form for this cell
        current = speaker.morphology.get_form(stem_id, slot_id)
        changed_form = alt_form(current)
        speaker.morphology.set_form(stem_id, slot_id, changed_form)
        # Also make stems differ to exercise stem_change flag
        speaker.morphology.stem_list[stem_id] = "wugX"

        # Manually deliver that token
        listener.hear(
            speaker=speaker, stem_index=stem_id, affix_index=slot_id, form=changed_form
        )
        did_change = listener.adopt_heard()
        self.assertTrue(did_change)
        self.assertEqual(listener.morphology.get_form(stem_id, slot_id), changed_form)
        self.assertTrue(listener.morphology.stem_changes[stem_id])

    def test_extend_no_steps_is_noop(self) -> None:
        """Agent.extend() returns False when pipeline has no steps."""
        logging.info("test_extend_no_steps_is_noop()")
        base = make_small_morph()
        a = Agent(
            1,
            base,
            1,
            {"method": "bernoulli", "p": 0.0},
            {"steps": [], "schedule": {"k": 0, "repeat": True, "stages": []}},
            {"method": "broadcast"},
        )
        before = deepcopy(a.morphology.get_form(1, 1))
        changed = a.extend()
        after = a.morphology.get_form(1, 1)
        self.assertFalse(changed)
        self.assertEqual(before, after)

    def test_step_sequence_between_two_agents(self) -> None:
        """Running step on both agents causes talk+adopt+extend in sequence."""
        logging.info("test_step_sequence_between_two_agents()")
        base = make_small_morph()
        # Use p=0.0 so adoption never changes, but inboxes are exercised and cleared
        a = Agent(
            1,
            base,
            4,
            {"method": "bernoulli", "p": 0.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        b = Agent(
            2,
            base,
            4,
            {"method": "bernoulli", "p": 0.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        a.connect(b)

        # a.step(): a→b communicate, then a adopts/extends (no-op for a)
        a.step()
        # b should have tokens now; a should not (it didn't receive anything yet)
        self.assertEqual(sum(b.inbox.values()), 4)
        self.assertEqual(sum(a.inbox.values()), 0)

        # b.step(): b→a communicate, then b adopts (clears inbox), then extend
        b.step()
        self.assertEqual(sum(a.inbox.values()), 4)  # b sent to a
        self.assertEqual(sum(b.inbox.values()), 0)  # b adopted (and cleared)

    def test_random_generation_and_stats(self) -> None:
        """Sanity check for random_generation and morphology statistics accessor."""
        logging.info("test_random_generation_and_stats()")
        base = make_small_morph()
        a = Agent(
            3,
            base,
            6,
            {"method": "bernoulli", "p": 0.0},
            {"steps": [], "schedule": {"k": 0}},
            {"method": "broadcast"},
        )
        samples = a.random_generation(10)
        self.assertLen(samples, 10)
        si, ai, f = samples[0]
        self.assertIsInstance(si, np.int64)
        self.assertIsInstance(ai, np.int64)
        self.assertIsInstance(f, str)

        stats = a.compute_morphology_statistics()
        # We only assert presence and types of a couple of keys since the exact values
        # depend on pynini optimization details.
        self.assertIn("paradigms", stats)
        self.assertIn("stem_alternate_patterns", stats)
        self.assertIsInstance(stats["paradigms"], int)
        self.assertIsInstance(stats["stem_alternate_patterns"], int)

        # repr includes agent id and cascade name
        r = repr(a)
        self.assertIn("<Agent 3", r)
        self.assertIn("Cascade", r)


if __name__ == "__main__":
    absltest.main()
