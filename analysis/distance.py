"""Utils for distance matrix computation."""
import numpy as np

from typing import Dict, Sequence


def diff(
    forms1: Sequence[str],
    forms2: Sequence[str],
    fine_grained: bool=False,
):
  if not fine_grained:
    return 0 if forms1 == forms2 else 1
  dist = 0
  for (f1, f2) in zip(forms1, forms2):
    if f1 != f2:
      dist += 1
  return dist / len(forms1)


def build_distance_matrix(
    lexicons: Dict[str, Sequence[str]],
    fine_grained: bool=False,
):
  dim = len(lexicons)
  mat = np.zeros([dim, dim])
  agents = sorted(list(lexicons.keys()))

  for i in range(dim):
    for j in range(i + 1, dim):
      dist = 0
      for (sig1, sig2) in zip(lexicons[agents[i]], lexicons[agents[j]]):
        dist += diff(sig1[0], sig2[0])
        dist += diff(sig1[1], sig2[1])
      mat[j, i] = dist
      mat[i, j] = dist
  return mat, agents
