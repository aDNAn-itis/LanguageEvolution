import random

from celtic.morphosyntax import FEM_SG, FEM_PL, MAS_SG, MAS_PL
from celtic.mutation import OSTEM_SG, ASTEM_SG, OSTEM_PL, ASTEM_PL
from celtic.mutation import CSTEM_SG, CSTEM_PL, CVCVC
from core.forms.classify_environments import EnvironmentClassifier
from core.lexicon.lexicon import Lexicon
from typing import Any, Callable, Dict, Sequence, Tuple

NO_MUTATE = "-Mutate"
MUTATE = "+Mutate"


def collect_training(
    a_na: Sequence[Tuple[str]],
    changes: Dict[str, Sequence[str]],
    matchers: Dict[str, Any],
    classifier: Callable[str, Dict[str, bool]],
    bound: str = "#",
    nochange: str = NO_MUTATE,
    change: str = MUTATE,
) -> Tuple[Sequence[Tuple[str]], EnvironmentClassifier]:
  """Construct training data and classifier

  Input of the form:

  (#adj, noun#adj)
  """
  training = []
  for i, o in a_na:
    if i.split(bound)[1][0] in list(changes.keys()):
      changed = nochange
      inp = i.split(bound)[1][0]
      out = o.split(bound)[1][0]
      if inp != out and out in changes[inp]:
        changed = change
      training.append((i, o, changed))
  environments = [t[1].split("#")[0] for t in training]
  targets = [t[2] for t in training]
  classifier = EnvironmentClassifier(
    environments=environments,
    targets=targets,
    matchers=matchers,
    classifier=classifier,
  )
  return training, classifier


def make_nouns(
    n: int = 1000,
    a_prop: float = 0.25,
    o_prop: float = 0.25,
    c_prop: float = 0.2,
    path: str = None,
) -> Sequence[str]:
  lexicon = Lexicon(template=CVCVC)
  nouns = lexicon.random(n)
  astems_end = int(n * a_prop)
  ostems_end = astems_end + int(n * o_prop)
  cstems_end1 = ostems_end + int(n * c_prop / 2)
  cstems_end2 = cstems_end1 + int(n * c_prop / 2)
  astems = [f"{n}{ASTEM_SG}{FEM_SG}" for n in nouns[:astems_end]]
  astems += [f"{n}{ASTEM_PL}{FEM_PL}" for n in nouns[:astems_end]]
  ostems = [f"{n}{OSTEM_SG}{MAS_SG}" for n in nouns[astems_end:ostems_end]]
  ostems += [f"{n}{OSTEM_PL}{MAS_PL}" for n in nouns[astems_end:ostems_end]]
  cstems = [f"{n}{CSTEM_SG}{FEM_SG}" for n in nouns[ostems_end:cstems_end1]]
  cstems += [f"{n}{CSTEM_SG}{MAS_SG}" for n in nouns[cstems_end1:cstems_end2]]
  cstems += [f"{n}{CSTEM_PL}{FEM_PL}" for n in nouns[ostems_end:cstems_end1]]
  cstems += [f"{n}{CSTEM_PL}{MAS_PL}" for n in nouns[cstems_end1:cstems_end2]]
  nouns = astems + ostems + cstems
  random.shuffle(nouns)
  if path is not None:
    with open(path, "w") as stream:
      for noun in nouns:
        stream.write(f"{noun}\n")
  return nouns, lexicon


def construct_lexicon(
    n: int = 1000,
    a_prop: float = 0.25,
    o_prop: float = 0.25,
    c_prop: float = 0.2,
    seed: int = 101,
):
  random.seed(seed)
  nouns, lexicon = make_nouns(n, a_prop, o_prop, c_prop)
  adjectives = lexicon.random(100)

  def get_modifier(n):
    adjective = random.choice(adjectives)
    if n.endswith(FEM_SG):
      return f"{adjective}{ASTEM_SG}{FEM_SG}"
    elif n.endswith(MAS_SG):
      return f"{adjective}{OSTEM_SG}{MAS_SG}"
    elif n.endswith(FEM_PL):
      return f"{adjective}{ASTEM_PL}{FEM_PL}"
    else:
      return f"{adjective}{OSTEM_PL}{MAS_PL}"

  nps = []
  for n in nouns:
    a = get_modifier(n)
    nps.append((f"#{a}", f"{n}#{a}"))

  return nps
