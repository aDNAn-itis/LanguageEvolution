"""Builds a dendrogram over the agents using lexical distances.
"""
import glob
import io
import numpy as np
import os
import matplotlib.pyplot as plt

from absl import app
from absl import flags
from absl import logging
from core.phonology.phonemes import MORPH_BOUNDARY
from PIL import Image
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
OUTPUTDIR = flags.DEFINE_string(
  "outputdir",
  None,
  "Output directory.",
)
YTOP = flags.DEFINE_float("ytop", -1, "Top of y range.")


def load_lexicons(tick: int) -> Dict[str, Tuple[Sequence[str]]]:
  paths = glob.glob(f"{LEXICONDIR.value}/agent_*_{tick:02d}_lexicon.txt")
  lexicons = {}
  for path in paths:
    agent = "_".join(path.split("/")[-1].split("_")[:2])
    with open(path) as s:
      for line in s:
        toks = line.strip().split("\t")
        if len(toks) == 8:  # Last field is dialect
          form_field = toks[-2]
          dialect = int(toks[-1])
        else:
          form_field = toks[-1]
          dialect = -1
        forms = [f.split(MORPH_BOUNDARY)[0] for f in form_field.split()]
        endings = toks[4].split(", ")
        agent_key = agent if dialect == -1 else f"{agent}/{dialect}"
        if agent_key not in lexicons:
          lexicons[agent_key] = []
        lexicons[agent_key].append((forms, endings))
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


def build_tree(
    mat: np.array,
    agents: Sequence[str],
    tick: int,
    seed: str,
    expt_path: str,
    outputdir: str,
) -> Image:
  condensed_matrix = squareform(mat)
  linkage_matrix = linkage(condensed_matrix, method="average")
  plt.figure(figsize=(10, 7))
  dendrogram(linkage_matrix, labels=agents, leaf_rotation=45)
  grain = "fine" if FINE_GRAINED.value else "coarse"
  title = (
    f"Form/affix-pattern distances, {grain}, seed {seed}, step {tick}"
  )
  plt.suptitle(title)
  plt.title(expt_path, fontsize=8)
  plt.xlabel("Agents")
  plt.ylabel("Distance")
  if YTOP.value > -1:
    plt.ylim(0, YTOP.value)
  png_path = (f"{outputdir}/tick_{tick:05d}_seed{seed}.png")
  plt.tight_layout()
  plt.savefig(png_path)
  buf = io.BytesIO()
  plt.savefig(buf, format="PNG")
  buf.seek(0)
  img = Image.open(buf).copy()
  buf.close()
  return img


def get_ticks():
  agent_0 = glob.glob(f"{LEXICONDIR.value}/agent_0_*_lexicon.txt")
  agent_0 = [s.split("/")[-1] for s in agent_0]
  ticks = sorted([int(f.split("_")[2]) for f in agent_0])
  return ticks


def get_seed():
  for s in LEXICONDIR.value.split("/"):
    if s.startswith("seed."):
      return s.split(".")[-1]
  return "-1"


def get_expt_path():
  path = []
  collect = False
  for s in LEXICONDIR.value.split("/"):
    if s.startswith("seed."):
      path.append(s)
      collect = True
    elif s.startswith("agent_stats"):
      collect = False
    elif collect:
      path.append(s)
  return ", ".join([s.replace(".", "=") for s in path])


def main(unused_argv):
  imgs = []
  seed = get_seed()
  expt_path = get_expt_path()
  if OUTPUTDIR.value:
    outputdir = OUTPUTDIR.value
  else:
    outputdir = f"{LEXICONDIR.value}/trees"
  os.makedirs(outputdir, exist_ok=True)
  for tick in get_ticks():
    lexicons = load_lexicons(tick)
    mat, agents = build_distance_matrix(lexicons)
    imgs.append(build_tree(mat, agents, tick, seed, expt_path, outputdir))
    logging.info(f"{tick}")
    plt.close()
  gif = f"{outputdir}/anim.gif"
  logging.info(f"Saving animation to {gif}")
  imgs[0].save(
    gif,
    save_all=True,
    append_images=imgs[1:],
    duration=100,
    loop=0,
  )


if __name__ == "__main__":
  flags.mark_flag_as_required("lexicondir")
  app.run(main)
