"""Test for Celtic Mutation."""

import celtic.mutation_2 as cm
import celtic.utils as cu
import core.forms.classify_environments as ce
import core.forms.form_classifier as fc
import core.phonology.phonrules as ph
import core.phonology.treerule as t
import pathlib
import pynini as py

from absl import flags
from absl.testing import absltest
from celtic.morphosyntax import FEM_SG, FEM_PL, MAS_SG, MAS_PL
from core.phonology.phonrules import Cascade
from typing import Sequence, Tuple

PLOT = flags.DEFINE_bool("plot", False, "Plot trees")
GENDATA = flags.DEFINE_bool("gendata", False, "Generate data")


MUTATE = "+Mutate"


class MutationsTester(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.nps = cu.construct_lexicon(n=5_000)
    cls.nps2 = cu.construct_lexicon(
      n=5_000,
      a_prop=0.1,
      o_prop=0.1,
      c_prop=0.8,
    )
    cls.base = pathlib.Path(__file__).parent.resolve()
    with open(f"{cls.base}/nouns_biased.txt") as stream:
      cls.nouns = [n.strip() for n in stream]
    with open(f"{cls.base}/adjectives.txt") as stream:
      cls.adjectives = [n.strip() for n in stream]

  def load_real_brythonic(self):
    with open(f"{self.base}/real_brythonic_2.txt") as stream:
      self.brythonic_golden = [n.strip() for n in stream]

  def load_real_goidelic(self):
    with open(f"{self.base}/real_goidelic_2.txt") as stream:
      self.goidelic_golden = [n.strip() for n in stream]

  def construct_data(
      self,
      cascade: Cascade,
      nps: Sequence[str],
  ):
    return [cascade.tostring(an) for (_, an) in nps]

  def test_rule_chain_brythonic(self) -> None:
    inp = f"sind+a{FEM_SG}#kat+a{FEM_SG}#modon+a{FEM_SG}"
    inp = cm.PROTO_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#moð%on+a{FEM_SG}")
    inp = cm.INSULAR_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#ṽ%oð%on+a{FEM_SG}")
    inp = cm.BRYTHONIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#g%ad%+a{FEM_SG}#ṽ%oð%on+a{FEM_SG}")
    inp = cm.APOCOPE.tostring(inp)
    self.assertEqual(inp, f"sind+{FEM_SG}#g%ad%+{FEM_SG}#ṽ%oð%on+{FEM_SG}")

  def test_rule_chain_goidelic(self) -> None:
    inp = f"sind+a{FEM_SG}#kat+a{FEM_SG}#modon+a{FEM_SG}"
    inp = cm.PROTO_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#moð%on+a{FEM_SG}")
    inp = cm.INSULAR_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#ṽ%oð%on+a{FEM_SG}")
    inp = cm.GOIDELIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#x%aθ%+a{FEM_SG}#ṽ%oð%on+a{FEM_SG}")
    inp = cm.APOCOPE.tostring(inp)
    self.assertEqual(inp, f"sind+{FEM_SG}#x%aθ%+{FEM_SG}#ṽ%oð%on+{FEM_SG}")

  def test_no_op(self) -> None:
    name = "Proto-Celtic"
    data = self.construct_data(Cascade(cm.PROTO_CELTIC), self.nps)
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.INSULAR_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    self.assertEqual(
      rule.tostring("lakuf+a/fem-sg#beað+a/fem-sg"),
      "lakuf+a/fem-sg#beað+a/fem-sg",
    )

  def test_insular(self) -> None:
    name = "Insular"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC),
      self.nps,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.INSULAR_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    self.assertEqual(
      rule.tostring("lakuf+a/fem-sg#beað+a/fem-sg"),
      "lakuf+a/fem-sg#v%eað+a/fem-sg",
    )

  def test_brythonic(self) -> None:
    name = "Brythonic"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.BRYTHONIC),
      self.nps,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.BRYTHONIC_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    if PLOT.value:
      tree.plot(title=name)
    self.assertEqual(
      rule.tostring("lakuf+a/fem-sg#peað+a/fem-sg"),
      "lakuf+a/fem-sg#b%eað+a/fem-sg",
    )

  def test_late_brythonic(self) -> None:
    name = "Late Brythonic"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.BRYTHONIC, cm.APOCOPE),
      self.nps,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.BRYTHONIC_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    if PLOT.value:
      tree.plot(title=name)
    cascade = Cascade(rule, cm.DELFEATS)
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_SG}#kol+{FEM_SG}"),
      f"kat+#g%ol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_PL}#kol+{FEM_PL}"),
      "kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_SG}#kol+{MAS_SG}"),
      f"kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_PL}#kol+{MAS_PL}"),
      f"kat+#g%ol+",
    )

  # Here we have too many consonant stems, so the mutation is lost. Once you
  # remove the endings and base the predictions on morphosyntactic features
  # alone, the best prediction is never to mutate.
  def test_late_brythonic2(self) -> None:
    name = "Late Brythonic, Heavy C-stems"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.BRYTHONIC, cm.APOCOPE),
      self.nps2,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.BRYTHONIC_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    if PLOT.value:
      tree.plot(title=name)
    cascade = Cascade(rule, cm.DELFEATS)
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_SG}#kol+{FEM_SG}"),
      f"kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_PL}#kol+{FEM_PL}"),
      "kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_SG}#kol+{MAS_SG}"),
      f"kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_PL}#kol+{MAS_PL}"),
      f"kat+#kol+",
    )

  def test_goidelic(self) -> None:
    name = "Goidelic"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.GOIDELIC),
      self.nps,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.GOIDELIC_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    self.assertEqual(
      rule.tostring("lakuf+a/fem-sg#peað+a/fem-sg"),
      "lakuf+a/fem-sg#f%eað+a/fem-sg",
    )
    if PLOT.value:
      tree.plot(title=name)

  def test_late_goidelic(self) -> None:
    name = "Late Goidelic"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.GOIDELIC, cm.APOCOPE),
      self.nps,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.GOIDELIC_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    cascade = Cascade(rule, cm.DELFEATS)
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_SG}#kol+{FEM_SG}"),
      f"kat+#x%ol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_PL}#kol+{FEM_PL}"),
      "kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_SG}#kol+{MAS_SG}"),
      f"kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_PL}#kol+{MAS_PL}"),
      f"kat+#x%ol+",
    )

  # Here we have too many consonant stems, so the mutation is lost. Once you
  # remove the endings and base the predictions on morphosyntactic features
  # alone, the best prediction is never to mutate.
  def test_late_goidelic2(self) -> None:
    name = "Late Goidelic, Heavy C-stems"
    data = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.GOIDELIC, cm.APOCOPE),
      self.nps2,
    )
    (_, tree, rule) = t.TreeRule.create_training_and_classifier(
      data=data,
      data_manipulator=cm.GOIDELIC_DATA_MANIPULATOR,
      sample_weights=None,
      name=name,
    )
    if PLOT.value:
      tree.plot(title=name)
    cascade = Cascade(rule, cm.DELFEATS)
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_SG}#kol+{FEM_SG}"),
      f"kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_PL}#kol+{FEM_PL}"),
      "kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_SG}#kol+{MAS_SG}"),
      f"kat+#kol+",
    )
    self.assertEqual(
      cascade.tostring(f"kat+{MAS_PL}#kol+{MAS_PL}"),
      f"kat+#kol+",
    )

  def test_gaelic_fish(self) -> None:
    cascade = Cascade(
      cm.PROTO_CELTIC,
      cm.INSULAR_CELTIC,
      cm.GOIDELIC_GENERIC,
      cm.GOIDELIC,
      cm.APOCOPE,
      cm.DELFEATS,
    )
    self.assertEqual(
      cascade.tostring(f"ɸeisk+oi{MAS_PL}#mār+oi{MAS_PL}"),
      "eisk+#ṽ%ār+",
    )
    self.assertEqual(
      cascade.tostring(f"ɸeisk+oi{MAS_PL}#koil+oi{MAS_PL}"),
      "eisk+#x%oil+",
    )

  def test_brythonic_fish(self) -> None:
    cascade = Cascade(
      cm.PROTO_CELTIC,
      cm.INSULAR_CELTIC,
      cm.BRYTHONIC_GENERIC, # Order in this way so that /gw/ gets mutated
      cm.BRYTHONIC,
      cm.APOCOPE,
      cm.DELFEATS,
    )
    self.assertEqual(
      cascade.tostring(f"ɸeisk+oi{MAS_PL}#mār+oi{MAS_PL}"),
      "eisk+#ṽ%ār+",
    )
    self.assertEqual(
      cascade.tostring(f"ɸeisk+oi{MAS_PL}#koil+oi{MAS_PL}"),
      "eisk+#g%oil+",
    )

  def test_real_stems_brythonic(self) -> None:
    cascade = Cascade(
      cm.PROTO_CELTIC,
      cm.BRYTHONIC_GENERIC, # Order in this way so that /gw/ gets mutated
      cm.INSULAR_CELTIC,
      cm.BRYTHONIC,
      cm.APOCOPE,
      cm.DELFEATS,
    )
    outputs = []
    for noun in self.nouns:
      for adj in self.adjectives:
        inp = f"{noun}#{adj}"
        outputs.append(cascade.tostring(inp))
    if GENDATA.value:
      with open(f"{self.base}/real_brythonic_2.txt", "w") as fp:
        for output in outputs:
          fp.write(f"{output}\n")
    self.load_real_brythonic()
    for i, o in zip(outputs, self.brythonic_golden):
      self.assertEqual(i, o)

  def test_real_stems_goidelic(self) -> None:
    cascade = Cascade(
      cm.PROTO_CELTIC,
      cm.GOIDELIC_GENERIC, # Order in this way so that /f/ gets mutated
      cm.INSULAR_CELTIC,
      cm.GOIDELIC,
      cm.APOCOPE,
      cm.DELFEATS,
    )
    outputs = []
    for noun in self.nouns:
      for adj in self.adjectives:
        inp = f"{noun}#{adj}"
        outputs.append(cascade.tostring(inp))
    if GENDATA.value:
      with open(f"{self.base}/real_goidelic_2.txt", "w") as fp:
        for output in outputs:
          fp.write(f"{output}\n")
    self.load_real_goidelic()
    for i, o in zip(outputs, self.goidelic_golden):
      self.assertEqual(i, o)


if __name__ == "__main__":
  absltest.main()
