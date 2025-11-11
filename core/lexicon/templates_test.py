"""Test for morphology."""

import core.forms.morphology as morph
import core.lexicon.lexicon as lexicon
import random

from absl import logging
from absl.testing import absltest
from core.lexicon.templates import TEMPLATES

random.seed(42)


class TemplateTester(absltest.TestCase):

    def test_suffixes(self) -> None:
      stem_list = ["aba", "kebo", "kibi", "ilba", "ken"]
      affix_lexicon = lexicon.Lexicon(template=TEMPLATES["VC"])
      affix_list = affix_lexicon.random(6)
      slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
      morphology = morph.Morphology(
        stem_list=stem_list,
        affix_list=affix_list,
        slot_frequencies=slot_frequencies,
        cascade=[],
        seed=666,
      )
      golden = ["aba+oθ", "aba+aŋ", "aba+ov", "aba+ox", "aba+iɣ", "aba+ad"]
      forms = [morphology.get_form(0, i) for i in range(len(affix_list))]
      self.assertEqual(forms, golden)

    def test_prefixes(self) -> None:
      stem_list = ["aba", "kebo", "kibi", "ilba", "ken"]
      affix_lexicon = lexicon.Lexicon(template=TEMPLATES["VC_"])
      affix_list = affix_lexicon.random(6)
      slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
      morphology = morph.Morphology(
        stem_list=stem_list,
        affix_list=affix_list,
        slot_frequencies=slot_frequencies,
        cascade=[],
        seed=666,
      )
      golden = ["ix_aba", "in_aba", "ah_aba", "œθ_aba", "it_aba", "ox_aba"]
      forms = [morphology.get_form(0, i) for i in range(len(affix_list))]
      self.assertEqual(forms, golden)

    def test_circumfixes(self) -> None:
      stem_list = ["aba", "kebo", "kibi", "ilba", "ken"]
      affix_lexicon = lexicon.Lexicon(template=TEMPLATES["VC_VC"])
      affix_list = affix_lexicon.random(6)
      slot_frequencies = list(range(1, len(affix_list) + 1))[-1::-1]
      morphology = morph.Morphology(
        stem_list=stem_list,
        affix_list=affix_list,
        slot_frequencies=slot_frequencies,
        cascade=[],
        seed=666,
      )
      golden = [
        "uŋ_aba+eb",
        "oɣ_aba+ag",
        "id_aba+um",
        "ew_aba+il",
        "ok_aba+el",
        "uθ_aba+ev",
      ]
      forms = [morphology.get_form(0, i) for i in range(len(affix_list))]
      self.assertEqual(forms, golden)



if __name__ == "__main__":
    absltest.main()
