"""Test phonologically-aware disguising functionality."""

from NewAIHistoricalLinguist.tools.disguise_2 import disguise

from absl import logging
from absl.testing import absltest


# Sample test forms from various languages
FORMS = [
  "siɡoruːbb+",
  "repˈoːn+it",
  "hɛɟ+nɛk",
  "idøːjaːraːʃ+nɒk",
  "myːki+tːulu+tele",
  "zbark+j'amo",
  "uːttørøː+veː",
  "ɒɡrɛʃsioːk+bɒn",
  "enɑm+pːˈɑkːːumise+le",
  "tɛjɛʃɛmbɛrɛk+keː",
  "toksikoloːɡuʃok+nɒk",
  "rap+iˈaːtis",
  "vɑhe+ɑjɑ+le",
  "tɛljɛʃsøɡɛk+keː",
  "pˈerbib+oː",
  "kisk+oɑ",
  "jeŋː+i",
  "eksuːd+ˈaːmus",
  "piloːtaː+vaː",
  "klabɔt+",
  "mirhaː+bɒn",
  "ˈɑlːːɑ+kːirjutːɑnu+tːeltː",
  "litɛr+",
  "riɒstoːk+kaː",
  "utaːneːɡɛtøː+bɛn",
  "mˈuːner+aːs",
  "ɒrɒɲozott+ɒk",
  "kohɑ+nʲime+st",
  "kɒmpoː+nɒk",
  "viːzʧɒpok+kaː",
  "lopːu#pel+i",
  "kostr'iŋg+o",
  "kˈoːɡit+ent",
  "ki͜ek+ːojen",
  "joɡoʃult+nɒk",
  "ɑ͜ine+ksiːn",
  "akkamp+j'ate",
  "ɤlːe+tːehɑs+tele",
  "mɛɡɒdaːʃok+nɒk",
  "øtsørøʃɛk+bɛn",
  "nɒɟɛʃteːji+kɛt",
  "ʁabʁu+ɔ̃",
  "bɛnʃøːʃeːɡɛʃ+bɛn",
  "fyː+vɛl",
  "ki͜eli#tɑ͜i+toːn",
  "ehitːus+tˈøːː+te",
  "hordaːr+t",
  "jˈɑhːte+",
  "dEkɔ̃sɑ̃tʁi+jɔ̃",
  "kyr+ʋæn",
]

# Expected transformations using phonologically-aware mapping
TRANSFORMS = [
  "sɯgørɨːbb+",
  "rəpˈøːn+ɯt",
  "hʌb+nʌk",
  "ɯdeːwɑːrɑːs+nɒk",
  "mʉːkɯ+tːɨlɨ+tələ",
  "zbɑrk+w'ɑmø",
  "ɨːttereː+vəː",
  "ɒgrʌssɯøːk+bɒn",
  "ənæm+pːˈækːːɨmɯsə+lə",
  "tʌwʌsʌmbʌrʌk+kəː",
  "tøksɯkøløːgɨsøk+nɒk",
  "rɑp+ɯˈɑːtɯs",
  "væhə+æwæ+lə",
  "tʌlwʌssegʌk+kəː",
  "pˈərbɯb+øː",
  "kɯsk+øæ",
  "wəŋː+ɯ",
  "əksɨːd+ˈɑːmɨs",
  "pɯløːtɑː+vɑː",
  "klɑbœt+",
  "mɯrhɑː+bɒn",
  "ˈælːːæ+kːɯrwɨtːænɨ+tːəltː",
  "lɯtʌr+",
  "rɯɒstøːk+kɑː",
  "ɨtɑːnəːgʌteː+bʌn",
  "mˈɨːnər+ɑːs",
  "ɒrɒmøzøtt+ɒk",
  "køhæ+nʷɯmə+st",
  "kɒmpøː+nɒk",
  "vɯːsʦɒpøk+kɑː",
  "løpːɨ#pəl+ɯ",
  "køstr'ɯŋg+ø",
  "kˈøːgɯt+ənt",
  "kɯ͜ək+ːøwən",
  "wøgøsɨlt+nɒk",
  "æ͜ɯnə+ksɯːn",
  "ɑkkɑmp+w'ɑtə",
  "ɤlːə+tːəhæs+tələ",
  "mʌgɒdɑːsøk+nɒk",
  "etseresʌk+bʌn",
  "nɒbʌstəːwɯ+kʌt",
  "ʁɑbʁɨ+œ̃",
  "bʌnseːsəːgʌs+bʌn",
  "fʉː+vʌl",
  "kɯ͜əlɯ#tæ͜ɯ+tøːn",
  "əhɯtːɨs+tˈeːː+tə",
  "hørdɑːr+t",
  "wˈæhːtə+",
  "dOkœ̃sæ̃dʁɯ+wœ̃",
  "kʉr+ʋɑn",
]


class Disguise2Tester(absltest.TestCase):

  def test_disguise(self) -> None:
    """Test that disguise produces expected outputs."""
    for form, expected in zip(FORMS, TRANSFORMS):
      result = disguise(form)
      self.assertEqual(result, expected,
                      f"disguise({form!r}) = {result!r}, expected {expected!r}")

  def test_deterministic(self) -> None:
    """Test that disguise is deterministic (same input -> same output)."""
    test_forms = FORMS[:10]
    for form in test_forms:
      result1 = disguise(form)
      result2 = disguise(form)
      self.assertEqual(result1, result2,
                      f"disguise({form!r}) is not deterministic")

  def test_one_to_one(self) -> None:
    """Test that different inputs produce different outputs."""
    results = [disguise(form) for form in FORMS]
    # Check that all results are unique
    self.assertEqual(len(results), len(set(results)),
                    "Some different inputs produced the same output")

  def test_preserves_length_markers(self) -> None:
    """Test that length markers are preserved."""
    forms_with_length = [f for f in FORMS if 'ː' in f]
    for form in forms_with_length:
      result = disguise(form)
      # Count length markers in input and output
      input_count = form.count('ː')
      output_count = result.count('ː')
      self.assertEqual(input_count, output_count,
                      f"Length markers not preserved in {form!r}")

  def test_preserves_boundaries(self) -> None:
    """Test that morpheme and word boundaries are preserved."""
    forms_with_boundaries = [f for f in FORMS if '+' in f or '#' in f]
    for form in forms_with_boundaries:
      result = disguise(form)
      # Check that boundaries are in the same positions
      for char in ['+', '#']:
        input_positions = [i for i, c in enumerate(form) if c == char]
        output_positions = [i for i, c in enumerate(result) if c == char]
        self.assertEqual(input_positions, output_positions,
                        f"Boundaries not preserved in {form!r}")


if __name__ == "__main__":
  absltest.main()
