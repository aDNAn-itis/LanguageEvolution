"""Tests for compression policies (DrasticSimplify, make_policy)."""

from absl import logging
from absl.testing import absltest

from typing import Tuple, Dict

from core.compression import DrasticSimplify, make_policy
from core.forms import morphology as morph
from core.phonology.phonrules import Cascade


# ----------------- helpers -----------------


def make_small_morph(n_lexemes: int = 5, n_slots: int = 3) -> morph.Morphology:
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
    """
    Force a row's stem-alternation signature by rewriting bases slot-wise.

    We map index 0 -> original base, 1 -> base_x, 2 -> base_y, etc.
    """
    # Build base strings per index
    base0, _ = morph.stem_and_suffix(m.get_form(row, 0))
    base_for: Dict[int, str] = {0: base0}
    # Pre-compute distinct alt bases we may need
    for idx in set(signature):
        if idx == 0:
            continue
        base_for[idx] = f"{base0}_alt{idx}"

    # Rewrite each slot with desired base + original suffix
    for s, idx in enumerate(signature):
        _, suf = morph.stem_and_suffix(m.get_form(row, s))
        print(suf)
        new_form = morph.make_form(base_for[idx], suf)
        m.set_form(row, s, new_form)

    # Sanity: verify resulting signature matches
    new_signature = tuple(m.stem_alternation_signature(row))
    # if signature starts with 1 and new signature starts with 0 we should exchange the values 0 and 1 in all positions
    # this is because the first stem will always be the base
    if new_signature[0] == 0 and signature[0] == 1:
        new_signature = tuple(1 if i == 0 else 0 for i in new_signature)

    assert new_signature == tuple(signature)


# ----------------- tests -----------------


class CompressionPolicyTester(absltest.TestCase):

    def test_make_policy_constructs_and_raises(self) -> None:
        logging.info("test_make_policy_constructs_and_raises()")
        pol = make_policy({"method": "drastic", "thresh": 0.8})
        self.assertIsInstance(pol, DrasticSimplify)
        self.assertAlmostEqual(pol.thresh, 0.8, places=7)

        with self.assertRaises(ValueError):
            _ = make_policy({"method": "not_a_method"})

    def test_drastic_simplify_majority_within_signature_set(self) -> None:
        """
        Group by set(sig). If a single signature attains >= thresh share within that group,
        all rows in the group should be mapped to the majority signature.
        """
        logging.info("test_drastic_simplify_majority_within_signature_set()")

        m = make_small_morph(n_lexemes=4, n_slots=3)
        # Create two signature types that share the same *set* of indices {0,1}:
        #   A, B, D: (0,0,1)  (majority, 3/4)
        #   C:       (0,1,1)  (minority, 1/4)
        set_row_signature_by_mutating(m, 0, (0, 0, 1))  # A
        set_row_signature_by_mutating(m, 1, (0, 0, 1))  # B
        set_row_signature_by_mutating(m, 2, (0, 1, 1))  # C (to be replaced)
        set_row_signature_by_mutating(m, 3, (0, 0, 1))  # D

        before_C = tuple(m.stem_alternation_signature(2))
        self.assertEqual(before_C, (0, 1, 1))

        # thresh = 0.75 ⇒ 3/4 passes
        comp = DrasticSimplify(thresh=0.75)
        changed = comp(m)

        self.assertTrue(changed)
        # Only C should be rewritten to majority signature (0,0,1)
        after_C = tuple(m.stem_alternation_signature(2))
        self.assertEqual(after_C, (0, 0, 1))
        # Others remain the same
        self.assertEqual(tuple(m.stem_alternation_signature(0)), (0, 0, 1))
        self.assertEqual(tuple(m.stem_alternation_signature(1)), (0, 0, 1))
        self.assertEqual(tuple(m.stem_alternation_signature(3)), (0, 0, 1))

        # Idempotent on second call (already simplified)
        changed_again = comp(m)
        self.assertFalse(changed_again)

    def test_drastic_simplify_noop_when_no_group_meets_threshold(self) -> None:
        """
        If the max share within a set(sig) group is below thresh, policy should not change anything.
        """
        logging.info("test_drastic_simplify_noop_when_no_group_meets_threshold()")

        m = make_small_morph(n_lexemes=4, n_slots=3)
        # Create distribution within {0,1} group: 2 vs 1 (2/3), plus one row with {0} only
        set_row_signature_by_mutating(m, 0, (0, 0, 1))  # type X
        set_row_signature_by_mutating(m, 1, (0, 0, 1))  # type X
        set_row_signature_by_mutating(m, 2, (0, 1, 1))  # type Y (minority)
        set_row_signature_by_mutating(m, 3, (0, 0, 0))  # singletons group {0}

        snapshot = [tuple(m.stem_alternation_signature(i)) for i in range(4)]

        comp = DrasticSimplify(thresh=0.9)  # higher than 2/3 ⇒ no replacement
        changed = comp(m)

        self.assertFalse(changed)
        self.assertEqual(
            [tuple(m.stem_alternation_signature(i)) for i in range(4)],
            snapshot,
        )

    def test_drastic_simplify_multiple_minority_rows_replaced(self) -> None:
        """
        When majority crosses threshold, *all* members of the group not equal to the majority
        signature should be replaced in one call.
        """
        logging.info("test_drastic_simplify_multiple_minority_rows_replaced()")

        m = make_small_morph(n_lexemes=5, n_slots=3)
        # Majority 3 rows: (0,0,1); two minority rows: (0,1,1) and (1,0,1)
        set_row_signature_by_mutating(m, 0, (0, 0, 1))
        set_row_signature_by_mutating(m, 1, (0, 0, 1))
        set_row_signature_by_mutating(m, 2, (0, 0, 1))
        set_row_signature_by_mutating(m, 3, (0, 1, 1))
        set_row_signature_by_mutating(m, 4, (1, 0, 1))
        # All five rows are in the same set(sig) group {0,1}

        comp = DrasticSimplify(thresh=0.6)  # 3/5 = 0.6 ⇒ passes
        changed = comp(m)
        self.assertTrue(changed)

        # Every row should now have the majority signature
        for i in range(5):
            self.assertEqual(tuple(m.stem_alternation_signature(i)), (0, 0, 1))

    def test_drastic_simplify_leaves_disjoint_signature_sets_alone(self) -> None:
        """
        Majority within one set(sig) must not affect other disjoint set(sig) groups.
        """
        logging.info("test_drastic_simplify_leaves_disjoint_signature_sets_alone()")

        m = make_small_morph(n_lexemes=5, n_slots=3)
        # Group G1 = {0,1}: majority (0,0,1)
        set_row_signature_by_mutating(m, 0, (0, 0, 1))
        set_row_signature_by_mutating(m, 1, (0, 0, 1))
        set_row_signature_by_mutating(m, 2, (0, 1, 1))
        # Group G2 = {0}: single row with (0,0,0)
        set_row_signature_by_mutating(m, 3, (0, 0, 0))
        # Group G3 = {0,1,2}: single row (0,1,2)
        set_row_signature_by_mutating(m, 4, (0, 1, 2))

        before_3 = tuple(m.stem_alternation_signature(3))
        before_4 = tuple(m.stem_alternation_signature(4))

        comp = DrasticSimplify(thresh=2 / 3)  # G1: 2/3 passes → row 2 will be changed
        changed = comp(m)
        self.assertTrue(changed)

        # Row 2 should flip to (0,0,1)
        self.assertEqual(tuple(m.stem_alternation_signature(2)), (0, 0, 1))
        # Disjoint groups unaffected
        self.assertEqual(tuple(m.stem_alternation_signature(3)), before_3)  # {0}
        self.assertEqual(tuple(m.stem_alternation_signature(4)), before_4)  # {0,1,2}


if __name__ == "__main__":
    absltest.main()
