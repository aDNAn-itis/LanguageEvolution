"""Test for Celtic Mutation."""

import celtic.mutation as cm
import celtic.utils as cu
import core.forms.classify_environments as ce
import core.forms.form_classifier as fc
import core.phonology.phonrules as ph
import pathlib
import pynini as py

from absl import flags
from absl.testing import absltest
from celtic.morphosyntax import FEM_SG, FEM_PL, MAS_SG, MAS_PL
from core.phonology.phonrules import Cascade
from typing import Sequence, Tuple

PLOT = flags.DEFINE_bool("plot", False, "Plot trees")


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
    base = pathlib.Path(__file__).parent.resolve()
    with open(f"{base}/nouns_biased.txt") as stream:
      cls.nouns = [n.strip() for n in stream]
    with open(f"{base}/adjectives.txt") as stream:
      cls.adjectives = [n.strip() for n in stream]
    with open(f"{base}/real_brythonic.txt") as stream:
      cls.brythonic_golden = [n.strip() for n in stream]
    with open(f"{base}/real_goidelic.txt") as stream:
      cls.goidelic_golden = [n.strip() for n in stream]


  def construct_data(
      self,
      cascade: Cascade,
      stage: str,
      nps: Sequence[Tuple[str]],
  ):
    return [(cascade.tostring(a), cascade.tostring(an)) for (a, an) in nps]

  def collect_training(self, results, name):
    inputs = []
    outputs = []
    environments = []
    for i, o in results:
      inputs.append(i.split("#")[1])
      outputs.append(o.split("#")[1])
      environments.append(o.split("#")[0])
    return ph.TreeRule.create_training_and_classifier(
      inputs=inputs,
      outputs=outputs,
      environments=environments,
      change=MUTATE,
      nochange="-Mutate",
      name=name,
      accessor=cm.mutation_change,
      matchers=cm.MATCHERS,
      classifier=cm.classifier,
    )

  def test_rule_chain_brythonic(self) -> None:
    inp = f"sind+a{FEM_SG}#kat+a{FEM_SG}#modon+a{FEM_SG}"
    inp = cm.PROTO_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#moðon+a{FEM_SG}")
    inp = cm.INSULAR_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#ṽoðon+a{FEM_SG}")
    inp = cm.BRYTHONIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#gad+a{FEM_SG}#ṽoðon+a{FEM_SG}")
    inp = cm.APOCOPE.tostring(inp)
    self.assertEqual(inp, f"sind+{FEM_SG}#gad+{FEM_SG}#ṽoðon+{FEM_SG}")

  def test_rule_chain_goidelic(self) -> None:
    inp = f"sind+a{FEM_SG}#kat+a{FEM_SG}#modon+a{FEM_SG}"
    inp = cm.PROTO_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#moðon+a{FEM_SG}")
    inp = cm.INSULAR_CELTIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#kat+a{FEM_SG}#ṽoðon+a{FEM_SG}")
    inp = cm.GOIDELIC.tostring(inp)
    self.assertEqual(inp, f"sind+a{FEM_SG}#xaθ+a{FEM_SG}#ṽoðon+a{FEM_SG}")
    inp = cm.APOCOPE.tostring(inp)
    self.assertEqual(inp, f"sind+{FEM_SG}#xaθ+{FEM_SG}#ṽoðon+{FEM_SG}")

  def test_no_op(self) -> None:
    name = "Proto-Celtic"
    results = self.construct_data(Cascade(cm.PROTO_CELTIC), name, self.nps)
    _, _, classifier, mutation = self.collect_training(results, name)
    self.assertEqual(
      mutation.tostring("lakuf+a/fem-sg#beað+a/fem-sg"),
      "lakuf+a/fem-sg#beað+a/fem-sg",
    )

  def test_insular(self) -> None:
    name = "Insular"
    results = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC),
      name,
      self.nps,
    )
    _, _, classifier, mutation = self.collect_training(results, name)
    self.assertEqual(
      mutation.tostring("lakuf+a/fem-sg#beað+a/fem-sg"),
      "lakuf+a/fem-sg#veað+a/fem-sg",
    )

  def test_brythonic(self) -> None:
    name = "Brythonic"
    results = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.BRYTHONIC),
      name,
      self.nps,
    )
    _, _, classifier, mutation = self.collect_training(results, name)
    self.assertEqual(
      mutation.tostring("lakuf+a/fem-sg#peað+a/fem-sg"),
      "lakuf+a/fem-sg#beað+a/fem-sg",
    )
    if PLOT.value:
      classifier.plot(title=name)

  def test_late_brythonic(self) -> None:
    name = "Late Brythonic"
    results = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.BRYTHONIC, cm.APOCOPE),
      name,
      self.nps,
    )
    _, _, classifier, mutation = self.collect_training(results, name)
    if PLOT.value:
      classifier.plot(title=name)
    cascade = Cascade(mutation, cm.DELFEATS)
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_SG}#kol+{FEM_SG}"),
      f"kat+#gol+",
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
      f"kat+#gol+",
    )

  def test_goidelic(self) -> None:
    name = "Goidelic"
    results = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.GOIDELIC),
      name,
      self.nps,
    )
    _, _, classifier, _ = self.collect_training(results, name)
    if PLOT.value:
      classifier.plot(title=name)

  def test_late_goidelic(self) -> None:
    name = "Late Goidelic"
    results = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.GOIDELIC, cm.APOCOPE),
      name,
      self.nps,
    )
    _, _, classifier, mutation = self.collect_training(results, name)
    if PLOT.value:
      classifier.plot(title=name)
    cascade = Cascade(mutation, cm.DELFEATS)
    self.assertEqual(
      cascade.tostring(f"kat+{FEM_SG}#kol+{FEM_SG}"),
      f"kat+#xol+",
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
      f"kat+#xol+",
    )

  # Here we have too many consonant stems, so the mutation is lost. Once you
  # remove the endings and base the predictions on morphosyntactic features
  # alone, the best prediction is never to mutate.
  def test_late_goidelic2(self) -> None:
    name = "Late Goidelic, Heavy C-stems"
    results = self.construct_data(
      Cascade(cm.PROTO_CELTIC, cm.INSULAR_CELTIC, cm.GOIDELIC, cm.APOCOPE),
      name,
      self.nps2,
    )
    _, changes, classifier, mutation = self.collect_training(results, name)
    if PLOT.value:
      classifier.plot(title=name)
    cascade = Cascade(mutation, cm.DELFEATS)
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
    self.assertIn(8, changes)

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
      "eisk+#ṽār+",
    )

  def test_brythonic_fish(self) -> None:
    cascade = Cascade(
      cm.PROTO_CELTIC,
      cm.INSULAR_CELTIC,
      cm.BRYTHONIC_GENERIC,
      cm.BRYTHONIC,
      cm.APOCOPE,
      cm.DELFEATS,
    )
    self.assertEqual(
      cascade.tostring(f"ɸeisk+oi{MAS_PL}#mār+oi{MAS_PL}"),
      "eisk+#ṽār+",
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
    i = 0
    for noun in self.nouns:
      for adj in self.adjectives:
        inp = f"{noun}#{adj}"
        out = cascade.tostring(inp)
        self.assertEqual(out, self.brythonic_golden[i])
        i += 1

  def test_real_stems_goidelic(self) -> None:
    cascade = Cascade(
      cm.PROTO_CELTIC,
      cm.GOIDELIC_GENERIC, # Order in this way so that /f/ gets mutated
      cm.INSULAR_CELTIC,
      cm.GOIDELIC,
      cm.APOCOPE,
      cm.DELFEATS,
    )
    i = 0
    for noun in self.nouns:
      for adj in self.adjectives:
        inp = f"{noun}#{adj}"
        out = cascade.tostring(inp)
        self.assertEqual(out, self.goidelic_golden[i])
        i += 1

  def test_mutation_condition(self) -> None:
    self.assertEqual(cm.mutation_change("ba", "va"), ("b", "v", True))
    self.assertEqual(cm.mutation_change("ba", "ba"), ("b", "b", True))
    self.assertEqual(cm.mutation_change("kʷa", "pa"), ("kʷ", "p", False))
    self.assertEqual(cm.mutation_change("kʷa", "gʷa"), ("kʷ", "gʷ", True))


if __name__ == "__main__":
  absltest.main()
