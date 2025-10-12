"""Builds a dendrogram over the agents using lexical distances.
"""
import glob
import numpy as np
import matplotlib.pyplot as plt

from absl import app
from absl import flags
from core.phonology.phonemes import MORPH_BOUNDARY
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from typing import Dict, Sequence, Tuple


FINE_GRAINED = flags.DEFINE_bool(
  "fine_grained",
  False,
  "Fine-grained comparison",
)
LEXICONDIR = flags.DEFINE_string(
  "lexicondir",
  None,
  "Directory containing lexicons.",
)
PNG = flags.DEFINE_string("png", None, "Output PNG")
TICK = flags.DEFINE_integer("tick", None, "Tick to use")


def load_lexicons() -> Dict[str, Tuple[Sequence[str]]]:
  paths = glob.glob(f"{LEXICONDIR.value}/agent_*_{TICK.value:02d}_lexicon.txt")
  lexicons = {}
  for path in paths:
    agent = "_".join(path.split("/")[-1].split("_")[:2])
    lexicons[agent] = []
    with open(path) as s:
      for line in s:
        toks = line.strip().split("\t")
        forms = " ".join([f.split(MORPH_BOUNDARY)[0] for f in toks[-1].split()])
        endings = toks[4]
        lexicons[agent].append((forms.split(), endings.split()))
  return lexicons


def build_distance_matrix(lexicons: Dict[str, Sequence[str]]):
  dim = len(lexicons)
  mat = np.zeros([dim, dim])
  agents = sorted(list(lexicons.keys()))

  def diff(forms1, forms2):
    if not FINE_GRAINED.value:
      return 0 if forms1 == forms2 else 1
    dist = 0
    for (f1, f2) in zip(forms1, forms2):
      if f1 != f2:
        dist += 1
    return dist / len(forms1)

  for i in range(dim):
    for j in range(i + 1, dim):
      dist = 0
      for (sig1, sig2) in zip(lexicons[agents[i]], lexicons[agents[j]]):
        dist += diff(sig1[0], sig2[0])
        dist += diff(sig1[1], sig2[1])
      mat[j, i] = dist
      mat[i, j] = dist
  return mat, agents


def build_tree(mat: np.array, agents: Sequence[str]):
  condensed_matrix = squareform(mat)
  linkage_matrix = linkage(condensed_matrix, method="average")
  plt.figure(figsize=(10, 7))
  dendrogram(linkage_matrix, labels=agents)
  plt.title(f"Form/affix-pattern distances, step {TICK.value}")
  plt.xlabel("Agents")
  plt.ylabel("Distance")
  plt.savefig(PNG.value)


def main(unused_argv):
  lexicons = load_lexicons()
  mat, agents = build_distance_matrix(lexicons)
  build_tree(mat, agents)



if __name__ == "__main__":
  flags.mark_flag_as_required("lexicondir")
  flags.mark_flag_as_required("png")
  flags.mark_flag_as_required("tick")
  app.run(main)
