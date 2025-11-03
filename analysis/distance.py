"""Utils for distance matrix computation."""
import glob
import numpy as np

from core.forms.utils import stem_and_affix
from Levenshtein import distance
from lexicon_splitter import load_lexicon
from typing import Dict, Sequence, Tuple


def load_lexicons(paths: str, tick: int) -> Dict[str, Tuple[Sequence[str]]]:
  paths = glob.glob(paths)
  lexicons = {}
  for path in paths:
    agent = "_".join(path.split("/")[-1].split("_")[:2])
    entries = load_lexicon(path)
    for entry in entries:
      form_field = entry["forms"]
      dialect = entry["dialect_idx"]
      component = entry["component_idx"]
      # TODO(rws): This will have to be generalized once we allow for prefixes,
      # etc.
      forms = [stem_and_affix(f)[0] for f in form_field.split()]
      endings = entry["endings"].split(", ")
      agent_key = agent if dialect == -1 else f"{agent}/{dialect}/{component}"
      if agent_key not in lexicons:
        lexicons[agent_key] = []
      lexicons[agent_key].append((forms, endings))
  return lexicons


def diff(
    forms1: Sequence[str],
    forms2: Sequence[str],
    fine_grained: bool=False,
    levenshtein: bool=False,
):
  if not (fine_grained or levenshtein):
    return 0 if forms1 == forms2 else 1
  dist = 0
  for (f1, f2) in zip(forms1, forms2):
    if f1 != f2:
      dist += distance(f1, f2) if levenshtein else 1
  return dist / len(forms1)


def build_distance_matrix(
    lexicons: Dict[str, Sequence[str]],
    fine_grained: bool=False,
    levenshtein: bool=False,
):
  dim = len(lexicons)
  mat = np.zeros([dim, dim])
  agents = sorted(list(lexicons.keys()))

  for i in range(dim):
    for j in range(i + 1, dim):
      dist = 0
      for (sig1, sig2) in zip(lexicons[agents[i]], lexicons[agents[j]]):
        dist += diff(sig1[0], sig2[0], fine_grained, levenshtein)
        dist += diff(sig1[1], sig2[1], fine_grained, levenshtein)
      mat[j, i] = dist
      mat[i, j] = dist
  return mat, agents
