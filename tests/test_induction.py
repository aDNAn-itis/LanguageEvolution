"""Tests for induction policies (TreeFill, make_policy)."""

from typing import Tuple, Dict

from absl import logging
from absl.testing import absltest

import core.forms.morphology as morph
from core.phonology.phonrules import Cascade
from core.induction import TreeFill, make_policy


# ----------------- helpers -----------------


def make_small_morph(n_lexemes: int = 4, n_slots: int = 3) -> morph.Morphology:
    """n_lexemes × n_slots morphology with empty cascade."""
    stems = [f"stem{i}" for i in range(n_lexemes)]
    affixes = [f"-{chr(ord('a') + j)}" for j in range(n_slots)]
    slot_freqs = [1.0] * n_slots
    return morph.Morphology(
        stem_list=stems,
        affix_list=affixes,
        slot_frequencies=slot_freqs,
        cascade=Cascade(*[]),
    )


def set_row_signature_by_mutating(
    m: morph.Morphology, row: int, signature: Tuple[int, ...]
) -> None:
    """Force a row's stem-alternation signature by rewriting bases slot-wise."""
    base0, _ = morph.stem_and_suffix(m.get_form(row, 0))
    base_for: Dict[int, str] = {0: base0}
    for idx in set(signature):
        if idx == 0:
            continue
        base_for[idx] = f"{base0}_alt{idx}"

    for s, idx in enumerate(signature):
        _, suf = morph.stem_and_suffix(m.get_form(row, s))
        new_form = morph.make_form(base_for[idx], suf)
        m.set_form(row, s, new_form)

    # Sanity: resulting signature matches the target
    assert tuple(m.stem_alternation_signature(row)) == tuple(signature)


# ----------------- tests -----------------


class InductionPolicyTester(absltest.TestCase):

    def test_make_policy_constructs_and_raises(self) -> None:
        """Factory returns TreeFill and rejects unknown method."""
        logging.info("test_make_policy_constructs_and_raises()")
        pol = make_policy({"method": "tree", "prob": 1e-3})
        self.assertIsInstance(pol, TreeFill)

        with self.assertRaises(ValueError):
            _ = make_policy({"method": "nope"})

    def test_treefill_noop_when_prob_zero(self) -> None:
        """If prob=0.0, no slots are masked (no -1), so nothing changes."""
        logging.info("test_treefill_noop_when_prob_zero()")
        m = make_small_morph()
        tf = TreeFill(prob=0.0, seed=0)
        changed = tf(m)
        self.assertFalse(changed)

    def test_treefill_fills_lowprob_rows_and_changes_signature(self) -> None:
        """
        With a moderate prob threshold, high-prob rows remain fully observed and
        provide training data; low-prob rows get masked (-1) and then filled by
        the tree to the majority pattern.
        """
        logging.info("test_treefill_fills_lowprob_rows_and_changes_signature()")

        m = make_small_morph(n_lexemes=4, n_slots=3)

        # Make one low-prob row have a non-default alternation so we can see a change.
        # Zipf: row index 0 is highest-prob; indices >=1 are lower-prob.
        set_row_signature_by_mutating(m, 2, (0, 1, 0))  # low-prob row with alternation

        # Choose prob so only the top row’s cells remain above threshold:
        # with slot_prob≈1/3 and top stem prob≈0.16 per cell, use 0.12.
        tf = TreeFill(prob=0.12, seed=7)  # trains with row 0; fills others

        # Before: row 2 has an alternation
        self.assertEqual(tuple(m.stem_alternation_signature(2)), (0, 1, 0))

        changed = tf(m)
        self.assertTrue(changed)

        # After: row 2 should be flattened by the learned tree (predict 0s)
        self.assertEqual(tuple(m.stem_alternation_signature(2)), (0, 0, 0))
        # Idempotent on a second pass
        # changed2 = tf(m)
        # self.assertFalse(changed2)
        # This test does not work since the low-probability cells are *always* flagged.
        changed = tf(m)
        self.assertEqual(tuple(m.stem_alternation_signature(2)), (0, 0, 0))

    def test_filler_rejects_mismatched_signature_lengths(self) -> None:
        """Internal _Filler should enforce consistent signature lengths."""
        logging.info("test_filler_rejects_mismatched_signature_lengths()")
        with self.assertRaises(ValueError):
            _ = TreeFill._Filler(training_signatures=[(0, 0), (0, 0, 0)])

    def test_treefill_sequential_completion(self) -> None:
        """
        Ensure that sequential filling respects already-filled prefix positions.
        Construct a case where slot 1 depends on slot 0's value.
        """
        logging.info("test_treefill_sequential_completion()")

        # Craft training signatures where slot1 equals slot0 (simple dependency).
        train = [
            (0, 0, 1),
            (1, 1, 0),
            (2, 2, 1),
        ]
        filler = TreeFill._Filler(
            training_signatures=train,
            use_num_slots=True,
            criterion="log_loss",
            random_state=123,
        )

        # Partially observed signature where slot0 will be observed (2) and slot1 masked.
        sig = (2, -1, 1)
        filled_seq = filler.fill(sig, sequential=True)
        # Expect slot1 predicted as 2 (copies slot0 pattern from training)
        self.assertEqual(filled_seq, (2, 2, 1))

        # Non-sequential should do the same here since others are observed, but we assert equality anyway.
        filled_nonseq = filler.fill(sig, sequential=False)
        self.assertEqual(filled_nonseq, (2, 2, 1))


if __name__ == "__main__":
    absltest.main()
