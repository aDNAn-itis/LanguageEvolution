"""Test for phonology."""

import core.phonology.phonemes as phonemes
import core.phonology.phonrules as phonrules
import pynini as py
import rule_library as lib

from absl import logging
from absl.testing import absltest


class PhonologyTester(absltest.TestCase):

    def test_similarity(self) -> None:
        """Tester for phonetic distance."""
        distance = phonemes.similarity("abat+'o", "abət+'o")
        self.assertAlmostEqual(distance, 0.857, 3)
        distance = phonemes.similarity("abat+'o", "abat+'o")
        self.assertAlmostEqual(distance, 1.0, 3)
        distance = phonemes.similarity("abat+'o", "grongo")
        self.assertAlmostEqual(distance, 0.154, 3)

    def test_phonrules(self) -> None:
        """Tester for phonological rules."""
        logging.info("test_phonrules()")
        tau = py.cross("t", "d")
        vowels = py.union("a", "e", "i", "o", "u")
        rule = phonrules.Rule(tau, vowels, vowels)
        self.assertEqual(rule.tostring("ata"), "ada")

    def test_change(self) -> None:
        """Tester for rule change."""
        logging.info("test_phonrules()")
        tau = py.union(
            *[py.cross("t", "d"), py.cross("p", "b"), py.cross("k", "g")],
        )
        vowels = py.union("a", "e", "i", "o", "u")
        rule = phonrules.Rule(tau, vowels, vowels)
        self.assertEqual(rule.change(), [('k', 'g'), ('p', 'b'), ('t', 'd')])
        tau = py.cross("t", "d").closure()
        rule = phonrules.Rule(tau, vowels, vowels)
        with self.assertRaises(py.FstOpError):
            rule.change()

    def test_rule_library(self) -> None:
        """Tester for phonological rule library."""
        logging.info("test_rule_library()")
        self.assertEqual(lib.ACCENT_SHIFT.tostring("a'bat+'o"), "abat+'o")
        self.assertEqual(lib.REDUCE_VOWEL.tostring("abat+'o"), "abət+'o")
        self.assertEqual(lib.REDUCE_VOWEL.tostring("ombt+'ed"), "ombt+'ed")
        self.assertEqual(lib.REDUCE_VOWEL.tostring("odoked+'im"), "odəkɨd+'im")
        cascade = phonrules.Cascade(lib.REDUCE_VOWEL, lib.DEL_SCHWA)
        self.assertEqual(cascade.tostring("odoked+'im"), "odkd+'im")
        cascade = phonrules.Cascade(
            lib.REDUCE_VOWEL,
            lib.DEL_SCHWA,
            lib.VOICING_ASSIMILATION,
        )
        self.assertEqual(cascade.tostring("abat+'o"), "apt+'o")
        self.assertEqual(cascade.tostring("aba+t'o"), "ap+t'o")
        self.assertEqual(cascade.tostring("aba+'to"), "ap+'to")
        cascade = phonrules.Cascade(
            lib.ACCENT_SHIFT,
            lib.REDUCE_VOWEL,
            lib.DEL_SCHWA,
            lib.VOICING_ASSIMILATION,
        )
        forms = [
            "'abat+os",
            "'abat+om",
            "'abat+'i",
            "'abat+'ek",
            "'abat+i",
            "'abat+'os",
            "'abat+'om",
            "'abat+'ekem",
        ]
        golden = [
            "'abat+os",
            "'abat+om",
            "apt+'i",
            "apt+'ek",
            "'abat+i",
            "apt+'os",
            "apt+'om",
            "apt+'ekem",
        ]
        surface_forms = [cascade.tostring(f) for f in forms]
        self.assertEqual(surface_forms, golden)
        # Test REDUCE
        self.assertEqual(lib.DEACCENT.tostring("'abat+'o"), "\"abat+'o")
        self.assertEqual(
            lib.REDUCE_VOWEL_AFTER_NON_ACCENT.tostring("\"abat+'o"),
            "\"abət+'o",
        )
        self.assertEqual(
            lib.REDUCE_VOWEL_AFTER_NON_ACCENT.tostring("ab\"at+'o"),
            "əb\"at+'o",
        )
        cascade = phonrules.Cascade(
            lib.DEACCENT,
            lib.REDUCE_VOWEL_AFTER_NON_ACCENT,
        )
        self.assertEqual(cascade.tostring("ab'at+'o"), "əb\"at+'o")
        self.assertEqual(cascade.tostring("'abat+'o"), "\"abət+'o")
        self.assertEqual(
            lib.NASAL_ASSIMILATION.tostring("top'in+bom"),
            "top'im+bom",
        )
        self.assertEqual(
            lib.IAMBIC_REVERSAL.tostring("top\"in+b'om"),
            "t\"opin+b'om",
        )

        self.assertEqual(lib.FRONTING.tostring("k'ad+i"), "k'ed+i")
        self.assertEqual(lib.FRONTING.tostring("k'ud+i"), "k'yd+i")
        self.assertEqual(lib.FRONTING.tostring("k'od+i"), "k'œd+i")
        cascade = phonrules.Cascade(
            lib.FRONTING,
            lib.FULL_REDUCE_VOWEL_AFTER_NON_ACCENT,
        )
        self.assertEqual(cascade.tostring("k'ad+i"), "k'ed+ə")
        self.assertEqual(cascade.tostring("k'ud+i"), "k'yd+ə")
        self.assertEqual(cascade.tostring("k'od+i"), "k'œd+ə")
        cascade = phonrules.Cascade(
            lib.FRONTING,
            lib.FULL_REDUCE_VOWEL_AFTER_NON_ACCENT,
            lib.APOCOPE,
        )
        self.assertEqual(cascade.tostring("k'ad+i"), "k'ed+")
        self.assertEqual(cascade.tostring("k'ud+i"), "k'yd+")
        self.assertEqual(cascade.tostring("k'od+i"), "k'œd+")
        self.assertEqual(cascade.tostring("k\"od+'i"), "k\"œd+'i")

        self.assertEqual(lib.FORTITION.tostring("kalj+i"), "kalj+i")
        self.assertEqual(lib.FORTITION.tostring("kalj+o"), "kalg+o")

        self.assertEqual(lib.VOWEL_ASSIMILATION.tostring("baka+is"), "baka+as")
        cascade = phonrules.Cascade(lib.VOWEL_ASSIMILATION, lib.VOWEL_DELETION)
        self.assertEqual(cascade.tostring("baka+is"), "bak+as")
        self.assertEqual(cascade.tostring("bake+is"), "bak+es")
        self.assertEqual(cascade.tostring("bake+amus"), "bak+emus")
        self.assertEqual(cascade.tostring("bakə+emus"), "bak+emus")
        self.assertEqual(cascade.tostring("ɣ'œkkɨ+ət"), "ɣ'œkk+ət")
        cascade = phonrules.Cascade(
            lib.DEACCENT,
            lib.IAMBIC_REVERSAL,
            lib.FRONTING,
            lib.REDUCE_VOWEL_AFTER_NON_ACCENT,
            lib.FORTITION,
            lib.VOWEL_ASSIMILATION,
            lib.VOWEL_DELETION,
        )
        self.assertEqual(cascade.tostring("ɣ'okki+as"), "ɣ'œkk+əs")
        cascade = phonrules.Cascade(
            lib.LATIN_VOWEL_ASSIMILATION,
            lib.VOWEL_DELETION,
        )
        self.assertEqual(cascade.tostring("lauda+o"), "laud+o")
        self.assertEqual(cascade.tostring("lauda+as"), "laud+as")
        self.assertEqual(cascade.tostring("lauda+es"), "laud+as")
        self.assertEqual(cascade.tostring("lauda+unt"), "laud+ant")
        self.assertEqual(cascade.tostring("lauda+'o"), "laud+'o")
        self.assertEqual(cascade.tostring("lauda+'as"), "laud+'as")
        self.assertEqual(cascade.tostring("lauda+'unt"), "laud+'ant")
        self.assertEqual(cascade.tostring("vide+o"), "vid+eo")
        self.assertEqual(cascade.tostring("vide+as"), "vid+es")
        self.assertEqual(cascade.tostring("vide+unt"), "vid+eunt")
        self.assertEqual(cascade.tostring("sali+o"), "sal+io")
        self.assertEqual(cascade.tostring("sali+as"), "sal+is")
        self.assertEqual(cascade.tostring("sali+unt"), "sal+iunt")
        cascade = phonrules.Cascade(lib.INTERVOCALIC_VOICING)
        self.assertEqual(cascade.tostring("soθo"), "soðo")
        self.assertEqual(cascade.tostring("soθ+o"), "soð+o")
        self.assertEqual(cascade.tostring("so+θo"), "so+ðo")
        self.assertEqual(cascade.tostring("so+θ'o"), "so+ð'o")
        cascade = phonrules.Cascade(
            lib.FINAL_DEVOICING,
        )
        self.assertEqual(cascade.tostring("soð"), "soθ")
        self.assertEqual(cascade.tostring("gad"), "gat")
        self.assertEqual(cascade.tostring("dog"), "dok")

    def test_rule_bundles(self) -> None:
        """Tester for predefined rule bundles."""
        logging.info("test_rule_bundles()")
        s1 = "ab'at+'o"
        s2 = "ab'ad+k'o"
        s3 = "ab'an+k'o"
        s4 = "tepab'an+k'o"
        cascade = phonrules.Cascade(*lib.CONSERVATIVE_1)
        self.assertEqual(cascade.tostring(s1), "\"abət+'o")
        self.assertEqual(cascade.tostring(s2), "\"abət+k'o")
        self.assertEqual(cascade.tostring(s3), "\"abəŋ+k'o")
        self.assertEqual(cascade.tostring(s4), "tep\"abəŋ+k'o")
        cascade = phonrules.Cascade(*lib.CONSERVATIVE_2)
        self.assertEqual(cascade.tostring(s1), "\"abət+'o")
        self.assertEqual(cascade.tostring(s2), "\"abət+k'o")
        self.assertEqual(cascade.tostring(s3), "\"abəŋ+k'o")
        self.assertEqual(cascade.tostring(s4), "tɨp\"abəŋ+k'o")
        cascade = phonrules.Cascade(*lib.RADICAL_1)
        self.assertEqual(cascade.tostring(s1), "\"apt+'o")
        self.assertEqual(cascade.tostring(s2), "\"apt+k'o")
        self.assertEqual(cascade.tostring(s3), "\"abŋ+k'o")
        self.assertEqual(cascade.tostring(s4), "tep\"abŋ+k'o")
        cascade = phonrules.Cascade(*lib.RADICAL_2)
        self.assertEqual(cascade.tostring(s1), "\"apt+'o")
        self.assertEqual(cascade.tostring(s2), "\"apt+k'o")
        self.assertEqual(cascade.tostring(s3), "\"abŋ+k'o")
        self.assertEqual(cascade.tostring(s4), "tp\"abŋ+k'o")

    def test_prefixes(self) -> None:
        """Tester for prefixes."""
        logging.info("test_rule_bundles()")
        s1 = "ko+ta_ab'at+'o"
        s2 = "ko+ta_ab'ad+k'o"
        s3 = "ko+ta_ab'an+k'o"
        s4 = "ko+ta_tepab'an+k'o"
        cascade = phonrules.Cascade(*lib.CONSERVATIVE_1)
        self.assertEqual(cascade.tostring(s1), "ko+ta_\"abət+'o")
        self.assertEqual(cascade.tostring(s2), "ko+ta_\"abət+k'o")
        self.assertEqual(cascade.tostring(s3), "ko+ta_\"abəŋ+k'o")
        self.assertEqual(cascade.tostring(s4), "ko+ta_tep\"abəŋ+k'o")


if __name__ == "__main__":
    absltest.main()
