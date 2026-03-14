"""Test for morphology."""

import core.forms.morphology as morph
import core.phonology.phonemes as phonemes
import core.phonology.phonrules as phonrules
import core.phonology.rule_library as rule_lib
import pynini as py

from absl import logging
from absl.testing import absltest


ALL_FORMS = """
ab'a+ka, "aba+t'i, ab'a+no, k'ebo+ka, k"ebo+t'i, k'ebo+no, kib'i+ka, k"ibi+t'i, kib'i+no, 'ilba+ka, "ilba+t'i, 'ilba+no, k'en+ka, k"en+t'i, k'en+no
əb'a+kə, "abə+t'i, əb'a+nə, k'ebə+kə, k"ebə+t'i, k'ebə+nə, kɨb'i+kə, k"ibɨ+t'i, kɨb'i+nə, 'ilbə+kə, "ilbə+t'i, 'ilbə+nə, k'en+kə, k"en+t'i, k'en+nə
b'a+k, "ab+t'i, b'a+n, k'eb+k, k"eb+t'i, k'eb+n, kb'i+k, k"ib+t'i, kb'i+n, 'ilb+k, "ilb+t'i, 'ilb+n, k'en+k, k"en+t'i, k'en+n
b'a+k, "ap+t'i, b'a+n, k'ep+k, k"ep+t'i, k'eb+n, kb'i+k, k"ip+t'i, kb'i+n, 'ilp+k, "ilp+t'i, 'ilb+n, k'en+k, k"en+t'i, k'en+n
b'a+k, "ap+t'i, b'a+n, k'ep+k, k"ep+t'i, k'eb+n, kb'i+k, k"ip+t'i, kb'i+n, 'ilp+k, "ilp+t'i, 'ilb+n, k'eŋ+k, k"en+t'i, k'en+n
""".strip()

ALL_FORMS_2 = """
ab'a+ka, "aba+t'i, ab'a+no, k'ebo+ka, k"ebo+t'i, k'ebo+no, kib'i+ka, k"ibi+t'i, kib'i+no, 'ilba+ka, "ilba+t'i, 'ilba+no, k'en+ka, k"en+t'i, k'en+no
əb'a+kə, "abə+t'i, əb'a+nə, k'ebə+kə, k"ebə+t'i, k'ebə+nə, kɨb'i+kə, k"ibɨ+t'i, kɨb'i+nə, 'ilbə+kə, "ilbə+t'i, 'ilbə+nə, k'en+kə, k"en+t'i, k'en+nə
əb'a+gə, "abə+d'i, əb'a+nə, k'ebə+gə, k"ebə+d'i, k'ebə+nə, kɨb'i+gə, k"ibɨ+d'i, kɨb'i+nə, 'ilbə+gə, "ilbə+d'i, 'ilbə+nə, k'en+kə, k"en+t'i, k'en+nə
""".strip()


class MorphologyTester(absltest.TestCase):

    def test_basic(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no"]
        all_forms = [s.strip() for s in ALL_FORMS.split("\n")]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        rules = [
            [rule_lib.DEACCENT, rule_lib.IAMBIC_REVERSAL],
            [rule_lib.REDUCE_VOWEL_AFTER_NON_ACCENT],
            [rule_lib.DEL_SCHWA],
            [rule_lib.VOICING_ASSIMILATION],
            [rule_lib.NASAL_ASSIMILATION],
        ]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
        )
        for i in range(len(rules)):
            cascade = phonrules.Cascade(*rules[i])
            morphology.set_cascade(cascade, cumulative=True)
            self.assertEqual(
                ", ".join(morphology.all_forms()),
                all_forms[i],
            )

    def test_basic_2(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no"]
        all_forms = [s.strip() for s in ALL_FORMS_2.split("\n")]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        rules = [
            [rule_lib.DEACCENT, rule_lib.IAMBIC_REVERSAL],
            [rule_lib.REDUCE_VOWEL_AFTER_NON_ACCENT],
            [rule_lib.INTERVOCALIC_VOICING],
        ]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
        )
        for i in range(len(rules)):
            cascade = phonrules.Cascade(*rules[i])
            morphology.set_cascade(cascade, cumulative=True)
            self.assertEqual(
                ", ".join(morphology.all_forms()),
                all_forms[i],
            )

    def test_basic_3(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        rules = [
            [rule_lib.DEACCENT, rule_lib.IAMBIC_REVERSAL],
            [rule_lib.REDUCE_VOWEL_AFTER_NON_ACCENT],
            [rule_lib.INTERVOCALIC_VOICING],
        ]
        cascade = phonrules.Cascade(*(rules[0] + rules[1]))
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
        )
        morphology.set_form(stem_index=2, affix_index=1, form="hoko+t'i")
        self.assertEqual(morphology.get_form(stem_index=2, affix_index=1), "hoko+t'i")
        cascade = phonrules.Cascade(*rules[2])
        morphology.set_cascade(cascade, cumulative=True)
        self.assertEqual(morphology.get_form(stem_index=2, affix_index=1), "hogo+d'i")

    def test_stem_form_is_target_settings(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no", "t'i"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=None,
        )
        morphology.set_form(
            stem_index=2,
            affix_index=1,  # Target is slot 1
            form="kubi+t'o",
            stem_form_is_target=True,
        )
        # Copy the new affix in this case
        self.assertEqual(morphology.get_form(stem_index=2, affix_index=1), "kubi+t'o")
        # But not in this case
        self.assertEqual(morphology.get_form(stem_index=2, affix_index=3), "kubi+t'i")

    def test_affix_form_is_target_settings(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no", "t'i"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=None,
        )
        morphology.set_form(
            stem_index=2,
            affix_index=1,  # Target is slot 1
            form="kubi+t'o",
            affix_form_is_target=True,
        )
        # Copy the new affix in this case
        self.assertEqual(morphology.get_form(stem_index=2, affix_index=1), "kubi+t'o")
        # And in this case
        self.assertEqual(morphology.get_form(stem_index=2, affix_index=3), "kib'i+t'o")
        # Also in this case
        self.assertEqual(morphology.get_form(stem_index=3, affix_index=3), "'ilba+t'o")
        # And this case
        self.assertEqual(morphology.get_form(stem_index=0, affix_index=1), "ab'a+t'o")


    def test_rng(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        rules = [
            [rule_lib.DEACCENT, rule_lib.IAMBIC_REVERSAL],
            [rule_lib.REDUCE_VOWEL_AFTER_NON_ACCENT],
            [rule_lib.DEL_SCHWA],
            [rule_lib.VOICING_ASSIMILATION],
            [rule_lib.NASAL_ASSIMILATION],
        ]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=666,
        )
        forms = morphology.random_generation(n=100)
        self.assertEqual(forms[0][-1], "'ilba+no")
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=123,
        )
        forms = morphology.random_generation(n=100)
        self.assertEqual(forms[0][-1], "kib'i+t'i")

    def test_serialization(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka", "t'i", "no"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=666,
            boundary="#",
        )
        serialized = morphology.to_serializable()
        new_obj = morph.Morphology.from_serializable(serialized)
        lexicon = morphology.dump_lexicon()
        new_lexicon = new_obj.dump_lexicon()
        self.assertEqual(lexicon, new_lexicon)
        self.assertEqual(new_obj.boundary, "#")

    def test_circumfixation(self) -> None:
        stem_list = ["ab'a", "k'ebo", "kib'i", "'ilba", "k'en"]
        affix_list = ["ka_ko", "t'i", "no_"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=666,
        )
        self.assertEqual(morphology.get_form(0, 0), "ka_ab'a+ko")
        self.assertEqual(morphology.get_form(0, 1), "ab'a+t'i")
        self.assertEqual(morphology.get_form(0, 2), "no_ab'a")

    def test_merge_paradigms(self) -> None:
        stem_list = [
            "aba", "kebo", "kibi", "ilba", "ken", "go",
            "nodo", "bodo", "godo", "frodo", "blodo", "zodo",
        ]
        affix_list = ["ko", "ku", "ki", "ka"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=666,
        )
        morphology.set_form(
            stem_index=stem_list.index("blodo"),
            affix_index=1,
            form="blodo+ky",
        )
        morphology.set_form(
            stem_index=stem_list.index("zodo"),
            affix_index=1,
            form="zodo+ky",
        )
        self.assertAlmostEqual(
            morphology.paradigm_probs["ko, ku, ki, ka"],
            0.9296,
            3,
        )
        self.assertAlmostEqual(
            morphology.paradigm_probs["ko, ky, ki, ka"],
            0.0703,
            3,
        )
        morphology.merge_paradigms(thresh=0.1)
        self.assertAlmostEqual(
            morphology.paradigm_probs["ko, ku, ki, ka"],
            1.0,
            3,
        )
        self.assertAlmostEqual(
            morphology.paradigm_probs["ko, ky, ki, ka"],
            0.0,
            3,
        )

    def test_stem_affix_proportion(self) -> None:
        stem_list = [
            "aba", "kebo", "kibi", "ilba", "ken", "go",
            "nodo", "bodo", "godo", "frodo", "blodo", "zodo",
        ]
        affix_list = ["ko", "ku", "ki", "ka"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=666,
        )
        morphology.set_form(
            stem_index=stem_list.index("blodo"),
            affix_index=1,
            form="blode+ki",
        )
        morphology.set_form(
            stem_index=stem_list.index("blodo"),
            affix_index=3,
            form="blode+ki",
        )
        sp, ap = morphology.stem_affix_proportion(
            stem_index=stem_list.index("blodo"),
            form="blode+ki",
        )
        self.assertEqual(sp, 0.5)
        self.assertEqual(ap, 0.75)
        sp, ap = morphology.stem_affix_proportion(
            stem_index=stem_list.index("zodo"),
            form="zodo+ki",
        )
        self.assertEqual(sp, 1.0)
        self.assertEqual(ap, 0.25)

    def test_lexeme_classes(self) -> None:
        stem_list = [
            "aba", "kebo", "kibi", "ilba", "ken", "go",
            "nodo", "bodo", "godo", "frodo", "blodo", "zodo",
        ]
        affix_list = ["ko", "ku", "ki", "ka"]
        slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
        cascade = []
        morphology = morph.Morphology(
            stem_list=stem_list,
            affix_list=affix_list,
            slot_frequencies=slot_frequencies,
            cascade=cascade,
            seed=666,
        )
        lexeme_classes = [0, 0, 1, 1, 2, -1, 1, 1, 0, 1, 1, 2]
        lexeme_classes_fn = lambda m: lexeme_classes
        self.assertEqual(morphology.class_cohorts(2), set())
        morphology.set_lexeme_classes(lexeme_classes_fn)
        self.assertEqual(morphology.class_to_lexemes[2], [4, 11])
        self.assertEqual(morphology.lexemes_to_class[100], -1)
        self.assertEqual(morphology.lexemes_to_class[2], 1)
        self.assertEqual(morphology.class_to_lexemes[-1], [])
        self.assertEqual(morphology.class_cohorts(2), set([3, 6, 7, 9, 10]))
        self.assertEqual(morphology.class_cohorts(19), set())
        self.assertEqual(morphology.class_cohorts(5), set())


if __name__ == "__main__":
    absltest.main()
