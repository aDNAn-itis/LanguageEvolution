# coding=utf-8
# Copyright 2024 Sakana AI - All Rights Reserved
# Unauthorized copying of this file, via any medium is strictly prohibited
# Proprietary and confidential
"""Test for language utilities."""

import os

import lexicon as lex
import math
import morphology as morph
import phonemes
import phonrules
import pynini as py
import rule_library as lib
import utils

from absl import app
from absl import flags
from absl import logging
from absl.testing import absltest
from base import BASE
from copy import deepcopy
from typing import Sequence


TEST_DATA = flags.DEFINE_string(
  "test_data",
  f"{BASE}/testdata",
  "Path to test data directory.",
)


class LanguageTester(absltest.TestCase):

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
      lib.DEL_MORPH,
    )
    forms = [
      "'abat+os", "'abat+om", "'abat+'i", "'abat+'ek",
      "'abat+i", "'abat+'os", "'abat+'om", "'abat+'ekem",
    ]
    golden = [
      "'abatos", "'abatom", "apt'i", "apt'ek",
      "'abati", "apt'os", "apt'om", "apt'ekem",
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
    cascade = phonrules.Cascade(lib.DEACCENT, lib.REDUCE_VOWEL_AFTER_NON_ACCENT)
    self.assertEqual(cascade.tostring("ab'at+'o"), "əb\"at+'o")
    self.assertEqual(cascade.tostring("'abat+'o"), "\"abət+'o")
    self.assertEqual(lib.NASAL_ASSIMILATION.tostring("top'in+bom"), "top'im+bom")
    self.assertEqual(lib.IAMBIC_REVERSAL.tostring("top\"in+b'om"), "t\"opin+b'om")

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

  def test_lexicon(self, k: int=10) -> None:
    """Tester for lexicon.

    Args:
      k: Number of forms to produce.
    """
    logging.info("test_lexicon()")
    lexicon = lex.Lexicon(lex.CVCCVC)
    self.assertIn("ŋag", lexicon.forms)
    self.assertIn("θipθiŋ", lexicon.forms)
    self.assertIn("θip", lexicon.forms)
    self.assertIn("θiŋ", lexicon.forms)
    self.assertEqual(len(lexicon.forms), 7_078_400)
    msg = f"{k} random forms: {' '.join(lexicon.random(n=k))}"
    logging.info(msg)


  def test_morphology(self) -> None:
    """Tester for morphology."""
    logging.info("test_morphology()")
    stems = lex.Lexicon(lex.TEMPLATES["S_CVCVC"])
    affixes = lex.Lexicon(lex.TEMPLATES["S_CVC"])
    stem_list = stems.random(100)
    affix_list = affixes.random(10)
    cascade = phonrules.Cascade(
      lib.DEACCENT,
      lib.IAMBIC_REVERSAL,
      lib.REDUCE_VOWEL_AFTER_NON_ACCENT,
      lib.VOICING_ASSIMILATION,
      lib.NASAL_ASSIMILATION,
    )
    slot_frequencies = lex.gen_relative_frequencies(affix_list)
    morphology = morph.Morphology(
      stem_list=stem_list,
      affix_list=affix_list,
      cascade=cascade,
      slot_frequencies=slot_frequencies,
    )
    patterns = morphology.stem_alternate_pattern_stats()
    for pattern in patterns:
      msg = f"{pattern}\t{len(patterns[pattern])}\t{patterns[pattern][0]}"
      logging.info(msg)
    random_forms = morphology.random_generation(n=1000)
    self.assertEqual(len(random_forms), 1000)
    for tup in random_forms[:10]:
      msg = f"{tup[0]}, {tup[1]}, {tup[2]}"
      logging.info(msg)
    form_27_6 = morphology.get_form(27, 6)
    morphology.set_form(27, 6, "sniggy+snoo")
    self.assertEqual(morphology.get_form(27, 6), "sniggy+snoo")
    self.assertNotEqual(morphology.get_form(27, 6), form_27_6)

  def test_morphology_update_from_synonym_system(self) -> None:
    """Tester for morphology."""
    logging.info("test_morphology_update_from_synonym_system()")
    stems = lex.Lexicon(lex.S_CVCVC)
    affixes = lex.Lexicon(lex.S_CVC)
    stem_list = stems.random(100)
    affix_list = affixes.random(10)
    cascade = phonrules.Cascade(
      lib.DEACCENT,
      lib.IAMBIC_REVERSAL,
      lib.REDUCE_VOWEL_AFTER_NON_ACCENT,
      lib.VOICING_ASSIMILATION,
      lib.NASAL_ASSIMILATION,
    )
    slot_frequencies = lex.gen_relative_frequencies(affix_list)
    morphology = morph.Morphology(
      stem_list=stem_list,
      affix_list=affix_list,
      cascade=cascade,
      slot_frequencies=slot_frequencies,
    )
    patterns = morphology.stem_alternate_pattern_stats()
    patterns_total = 0
    for pattern in patterns:
      msg = f"{pattern}\t{len(patterns[pattern])}\t{patterns[pattern][0]}"
      logging.info(msg)
      patterns_total += len(patterns[pattern])
    synonym_system = morphology.create_synonym_system()
    updates = synonym_system.all_possible_updates()
    if updates:
      morphology.update_from_synonym_system(updates[0].new_system)
      patterns = deepcopy(patterns)
      new_patterns = morphology.stem_alternate_pattern_stats()
      new_patterns_total = 0
      logging.info("New patterns")
      for pattern in new_patterns:
        msg = (
          f"{pattern}\t{len(new_patterns[pattern])}"
          f"\t{new_patterns[pattern][0]}"
        )
        logging.info(msg)
        new_patterns_total += len(new_patterns[pattern])
      self.assertGreater(len(patterns), len(new_patterns))
      self.assertEqual(patterns_total, new_patterns_total)
    else:
      logging.error(
        "synonym_system.all_possible_updates() produced no updates"
      )

  def test_stem_referrals(self) -> None:
    """Tester for compute_stem_referrals."""
    logging.info("test_stem_referrals()")
    morphology = morph.Morphology(
      stem_list=[],
      affix_list=[],
      cascade=None,
      slot_frequencies=[],
    )
    # Carstairs-McCarthy's actual Italian verbs
    #
    # Carstairs-McCarthy, Andrew. 2010. The Evolution of Morphology. Oxford:
    # Oxford University Press. (p. 146)
    #
    # Each pattern is indicative, followed by subjunctive:
    pattern1 = "111111" + "111111"
    pattern2 = "111221" + "111221"
    pattern3 = "122221" + "111221"
    pattern4 = "122331" + "111331"
    patterns = [pattern1, pattern2, pattern3, pattern4]
    principal_parts, referrals = morphology.compute_stem_referrals(
      patterns=patterns,
    )
    self.assertEqual(principal_parts, [0, 1, 3])
    self.assertEqual(referrals, [[0, 5, 6, 7, 8, 11], [1, 2], [3, 4, 9, 10]])
    # The supposedly illegal cases (pp. 151-152), with two copied from above for
    # ease of readability:
    pattern1 = "111111" + "111111"
    pattern3 = "122221" + "111221"
    pattern3a = "122221" + "111222"
    pattern3b = "122221" + "222221"
    patterns = [pattern1, pattern3, pattern3a, pattern3b]
    principal_parts, referrals = morphology.compute_stem_referrals(
      patterns=patterns,
    )
    self.assertEqual(principal_parts, [0, 1, 6, 11])
    self.assertEqual(referrals, [[0, 5], [1, 2, 3, 4, 9, 10], [6, 7, 8], [11]])
    # Hmm: doesn't look notably more complicated than the actual cases, just
    # differently distributed. For the actual system one needs to know the forms
    # for the 1sg indicative, 2nd sg indicative and 1st pl indicative, then you
    # will know the rest. For the second "illegal" case, you need to know, again,
    # the 1sg and 2sg indicative forms, and then the 1st sg subjunctive. The 3rd
    # plural subjunctive also needs to be memorized on its own. Fine, but that's
    # not a big difference. What might mitigate against it is that presumably the
    # 3rd plural subjunctive is a relatively rare form, and one might not see that
    # many examples. But this is not an issue that would require the brain to
    # "intervene and enforce deviations from what a purely phonological basis
    # would lead one to expect" (p. 151). It would merely be less likely given the
    # rarity of the to-be-memorized form.

  def test_p_from_inclusion_exclusion(self) -> None:
    """Tests utils.p_from_inclusion_exclusion()."""
    logging.info("test_p_from_inclusion_exclusion()")
    with open(os.path.join(TEST_DATA.value, "six_die_tosses.txt")) as s:
      tosses = [line.strip() for line in s.readlines()]
    # 3 faces
    tot = 0
    for toss in tosses:
      if "2" in toss and "3" in toss and "4" in toss:
        tot += 1
    empirical_prob = tot / len(tosses)
    logging.info(f"{empirical_prob=}")
    estimated_prob = utils.p_from_inclusion_exclusion([1/6, 1/6, 1/6], 6)
    logging.info(f"{estimated_prob=}")
    self.assertTrue(math.isclose(estimated_prob, empirical_prob, rel_tol=0.00001))
    # 4 faces
    tot = 0
    for toss in tosses:
      if "2" in toss and "3" in toss and "4" in toss and "5" in toss:
        tot += 1
    empirical_prob = tot / len(tosses)
    logging.info(f"{empirical_prob=}")
    estimated_prob = utils.p_from_inclusion_exclusion([1/6, 1/6, 1/6, 1/6], 6)
    logging.info(f"{estimated_prob=}")
    self.assertTrue(math.isclose(estimated_prob, empirical_prob, rel_tol=0.00001))
    n = 3
    while True:
      n += 1
      estimated_prob = utils.p_from_inclusion_exclusion([1/6, 1/6, 1/6], n)
      if estimated_prob > 0.99:
        break
    logging.info(f"{estimated_prob=} for {n} trials")
    self.assertEqual(n, 32)

  def test_estimate_corpus_for_coverage(self) -> None:
    logging.info("test_estimate_corpus_for_coverage()")
    affix_list = [""] * 12

    def gen_slot_frequencies(ints: Sequence[int]) -> Sequence[float]:
      tot = sum(ints)
      return [i / tot for i in ints]

    slot_frequencies = gen_slot_frequencies(
      [10, 10, 10, 8, 8, 8, 3, 3, 3, 2, 2, 2],
    )
    morphology = morph.Morphology(
      stem_list=[],
      affix_list=affix_list,
      cascade=None,
      slot_frequencies=slot_frequencies,
    )
    text_size = morphology.estimate_corpus_for_coverage(
      principal_parts=[0, 1, 6, 11],
      prob=0.99,
    )
    self.assertEqual(text_size, 160)
    logging.info("text_size = %d", text_size)

    slot_frequencies = gen_slot_frequencies(
      [100, 90, 85, 72, 93, 55, 3, 1, 2, 3, 4, 1],
    )
    morphology = morph.Morphology(
      stem_list=[],
      affix_list=affix_list,
      cascade=None,
      slot_frequencies=slot_frequencies,
    )
    text_size = morphology.estimate_corpus_for_coverage(
      principal_parts=[0, 1, 6, 11],
      prob=0.99,
    )
    self.assertEqual(text_size, 2342)
    logging.info("text_size = %d", text_size)

    slot_frequencies = [
      0.1579, 0.1316, 0.1236, 0.1179, 0.1093, 0.0952,
      0.0917, 0.0783, 0.0687, 0.0154, 0.0099, 0.0004,
    ]
    morphology = morph.Morphology(
      stem_list=[],
      affix_list=affix_list,
      cascade=None,
      slot_frequencies=slot_frequencies,
    )
    text_size = morphology.estimate_corpus_for_coverage(
      principal_parts=[0, 3, 5, 11],
      prob=0.99
    )
    self.assertEqual(text_size, 11_510)
    logging.info("text_size = %d", text_size)

  def test_word_forms(self) -> None:
    stem = "ch'ed"
    stem_prob = 0.03
    affixes = ["ab", "k'an", "an", "al'o"]
    affix_probs = [0.3, 0.3, 0.2, 0.2]
    cascade = phonrules.Cascade(
      lib.DEACCENT,
      lib.IAMBIC_REVERSAL,
      lib.REDUCE_VOWEL_AFTER_NON_ACCENT,
      lib.VOICING_ASSIMILATION,
      lib.NASAL_ASSIMILATION,
    )
    word_forms = morph.WordForms(
      stem=stem,
      affixes=affixes,
      stem_prob=stem_prob,
      affix_probs=affix_probs,
      cascade=cascade,
    )
    self.assertEqual(
      word_forms.forms,
      ["ch'ed+əb", "ch\"et+k'an", "ch'ed+ən", "ch\"ed+əl'o"],
    )
    self.assertEqual(word_forms.stem_alternation_signature_string, "0100")
    self.assertEqual(word_forms.paradigm_pattern_string, "əb, k'an, ən, əl'o")
    self.assertEqual(word_forms.predictable_forms(), [True, True, True, True])
    word_forms.set_form(2, "zed+'an")
    self.assertEqual(
      word_forms.forms,
      ["ch'ed+əb", "ch\"et+k'an", "zed+'an", "ch\"ed+əl'o"],
    )
    self.assertEqual(word_forms.stem_alternation_signature_string, "0120")
    self.assertEqual(word_forms.paradigm_pattern_string, "əb, k'an, 'an, əl'o")
    self.assertEqual(word_forms.predictable_forms(), [True, True, False, True])

  def test_morphology_again(self) -> None:
    stems = ["ch'ed", "z'od", "g'ak", "g'o", "m'el", "z'ig"]
    affixes = ["ab", "k'an", "an", "al'o"]
    affix_probs = [0.3, 0.3, 0.2, 0.2]
    cascade = phonrules.Cascade(
      lib.DEACCENT,
      lib.IAMBIC_REVERSAL,
      lib.REDUCE_VOWEL_AFTER_NON_ACCENT,
      lib.VOICING_ASSIMILATION,
      lib.NASAL_ASSIMILATION,
    )
    morphology = morph.Morphology(
      stem_list=stems,
      affix_list=affixes,
      cascade=cascade,
      slot_frequencies=affix_probs,
    )
    golden_lexicon_str = """
0100	əb, k'an, ən, əl'o	ch'ed	ch'ed+əb	ch"et+k'an	ch'ed+ən	ch"ed+əl'o
0100	əb, k'an, ən, əl'o	z'od	z'od+əb	z"ot+k'an	z'od+ən	z"od+əl'o
0000	əb, k'an, ən, əl'o	g'ak	g'ak+əb	g"ak+k'an	g'ak+ən	g"ak+əl'o
0000	əb, k'an, ən, əl'o	g'o	g'o+əb	g"o+k'an	g'o+ən	g"o+əl'o
0000	əb, k'an, ən, əl'o	m'el	m'el+əb	m"el+k'an	m'el+ən	m"el+əl'o
0100	əb, k'an, ən, əl'o	z'ig	z'ig+əb	z"ik+k'an	z'ig+ən	z"ig+əl'o
""".strip()
    lexicon_str = "\n".join(["\t".join(line) for line in morphology.dump_lexicon()])
    self.assertEqual(golden_lexicon_str, lexicon_str)
    morphology.set_form(affix_index=2, stem_index=0, form="zed+'an")
    golden_lexicon_str = """
0120	əb, k'an, 'an, əl'o	ch'ed	ch'ed+əb	ch"et+k'an	zed+'an	ch"ed+əl'o
0100	əb, k'an, ən, əl'o	z'od	z'od+əb	z"ot+k'an	z'od+ən	z"od+əl'o
0000	əb, k'an, ən, əl'o	g'ak	g'ak+əb	g"ak+k'an	g'ak+ən	g"ak+əl'o
0000	əb, k'an, ən, əl'o	g'o	g'o+əb	g"o+k'an	g'o+ən	g"o+əl'o
0000	əb, k'an, ən, əl'o	m'el	m'el+əb	m"el+k'an	m'el+ən	m"el+əl'o
0100	əb, k'an, ən, əl'o	z'ig	z'ig+əb	z"ik+k'an	z'ig+ən	z"ig+əl'o
""".strip()
    lexicon_str = "\n".join(["\t".join(line) for line in morphology.dump_lexicon()])
    self.assertEqual(golden_lexicon_str, lexicon_str)


if __name__ == "__main__":
  absltest.main()
