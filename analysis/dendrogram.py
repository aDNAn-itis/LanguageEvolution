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

from distance import build_distance_matrix
from lexicon_splitter import load_lexicon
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
    entries = load_lexicon(path)
    for entry in entries:
      form_field = entry["forms"]
      dialect = entry["dialect_idx"]
      component = entry["component_idx"]
      forms = [f.split(MORPH_BOUNDARY)[0] for f in form_field.split()]
      endings = entry["endings"].split(", ")
      agent_key = agent if dialect == -1 else f"{agent}/{dialect}/{component}"
      if agent_key not in lexicons:
        lexicons[agent_key] = []
      lexicons[agent_key].append((forms, endings))
  return lexicons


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
    mat, agents = build_distance_matrix(lexicons, FINE_GRAINED.value)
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
