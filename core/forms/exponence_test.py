"""Test for exponence."""

import core.forms.exponence as ex

from absl import logging
from absl.testing import absltest


class ExponenceTester(absltest.TestCase):

    def test_basic(self) -> None:
      mood = ex.Feature(
        name="mood",
        values=["ind", "sub"],
        forms=["o++", "a++"],
        freqs=[10, 3],
        num_positions=3,
      )
      number = ex.Feature(
        name="number",
        values=["sg", "pl"],
        forms=["++", "+m+"],
        freqs=[3, 2],
        num_positions=3,
      )
      person = ex.Feature(
        name="person",
        values=["1", "2", "3"],
        forms=["++o", "++s", "++t"],
        freqs=[3, 3, 5],
        num_positions=3,
      )
      exponence = ex.Exponence(features=[mood, number, person])
      self.assertEqual(
        exponence.exponent("mood=ind,number=sg,person=1"),
        "o++o",
      )

    def test_multiple_exponence(self) -> None:
      number = ex.Feature(
        name="number",
        values=["sg", "pl"],
        forms=["o++", "i++k"],
        freqs=[10, 3],
        num_positions=3,
      )
      cas = ex.Feature(
        name="case",
        values=["nom", "gen", "dat", "acc"],
        forms=["+s+", "+o+", "+i+", "+m+s"],
        freqs=[5, 3, 3, 2],
        num_positions=3,
      )
      exponence = ex.Exponence(features=[number, cas])
      self.assertEqual(exponence.exponent("case=acc,number=sg"), "o+m+s")
      self.assertEqual(exponence.exponent("case=acc,number=pl"), "i+m+k")
      new_exponence = ex.reconstruct_exponence(
        exponence.featvals,
        exponence.forms,
      )
      self.assertEqual(new_exponence.exponent("case=acc,number=sg"), "o+m+")
      self.assertEqual(new_exponence.exponent("case=acc,number=pl"), "i+m+k")


if __name__ == "__main__":
    absltest.main()
